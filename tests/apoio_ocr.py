"""Apoio dos testes da Imagens sintéticas, janela em multipart e worker de teste.

As imagens trazem só o cabeçalho que o gateway lê (dimensões) e um rótulo que o
worker de teste usa para decidir o que responder. Nenhuma é página real.
"""

from __future__ import annotations

import asyncio
import json
import struct
import time
import zlib
from dataclasses import dataclass, field
from typing import Any

import httpx

from conftest import TOKEN_INDEXADOR, TOKEN_PESQUISA, ambiente_base

PESOS_SHA256 = "ab12" * 16
MODELO = "LightOnOCR-2-1B"
TEXTO_UTIL = "Texto da página com letras suficientes para passar na régua do app cliente. " * 3


def jpeg(largura: int = 1000, altura: int = 1400, rotulo: str = "") -> bytes:
    """JPEG sintético: SOI, comentário com o rótulo, SOF0 com as dimensões e EOI."""
    comentario = rotulo.encode()
    com = b"\xff\xfe" + struct.pack(">H", len(comentario) + 2) + comentario
    sof = b"\xff\xc0" + struct.pack(">HBHHB", 17, 8, altura, largura, 3) + b"\x01\x22\x00\x02\x11\x01\x03\x11\x01"
    return b"\xff\xd8" + com + sof + b"\xff\xd9"


def jpeg_corrompido(rotulo: str = "") -> bytes:
    return b"\xff\xd8\xff" + b"\x13\x37" * 40 + rotulo.encode()


def png(largura: int = 1000, altura: int = 1400, rotulo: str = "") -> bytes:
    def pedaco(tipo: bytes, dados: bytes) -> bytes:
        return struct.pack(">I", len(dados)) + tipo + dados + struct.pack(">I", zlib.crc32(tipo + dados))

    ihdr = struct.pack(">IIBBBBB", largura, altura, 8, 2, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + pedaco(b"IHDR", ihdr) + pedaco(b"tEXt", b"rotulo\x00" + rotulo.encode()) + pedaco(b"IEND", b"")


def webp(largura: int = 1000, altura: int = 1400, rotulo: str = "") -> bytes:
    vp8x = b"VP8X" + struct.pack("<I", 10) + b"\x00\x00\x00\x00" + (largura - 1).to_bytes(3, "little") + (altura - 1).to_bytes(3, "little")
    extra = rotulo.encode()
    extra += b"\x00" * (len(extra) % 2)
    rotulado = b"ROTL" + struct.pack("<I", len(extra)) + extra
    corpo = b"WEBP" + vp8x + rotulado
    return b"RIFF" + struct.pack("<I", len(corpo)) + corpo


def gif(rotulo: str = "") -> bytes:
    return b"GIF89a" + struct.pack("<HH", 100, 100) + b"\x00\x00\x00" + rotulo.encode() + b";"


def bearer(token: str = TOKEN_INDEXADOR) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


def janela(
    paginas: list[tuple[int, bytes] | tuple[int, bytes, str]],
    *,
    escritorio: str | None = "0190f0c2-0000-7000-8000-00000000e5c0",
    numeros: list[Any] | None = None,
    metadados: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Argumentos de `httpx.post` para uma janela em multipart (`files`)."""
    if metadados is None:
        metadados = {"paginas": numeros if numeros is not None else [p[0] for p in paginas]}
        if escritorio is not None:
            metadados["escritorio"] = escritorio
    arquivos = []
    for item in paginas:
        numero, dados = item[0], item[1]
        tipo = item[2] if len(item) > 2 else "image/jpeg"
        arquivos.append((f"pagina-{numero}", (f"pagina-{numero}", dados, tipo)))
    # A parte `metadados` vai como campo do próprio multipart, mesmo sem páginas.
    return {"files": [("metadados", (None, json.dumps(metadados), "application/json")), *arquivos]}


def multipart_manual(partes: list[tuple[str, str | None, bytes]], fronteira: str = "fronteira-de-teste") -> tuple[bytes, str]:
    """Corpo multipart montado à mão: lista de (nome, Content-Type ou None, bytes)."""
    corpo = b""
    for nome, tipo, dados in partes:
        corpo += f"--{fronteira}\r\n".encode()
        corpo += f'Content-Disposition: form-data; name="{nome}"; filename="{nome}"\r\n'.encode()
        if tipo:
            corpo += f"Content-Type: {tipo}\r\n".encode()
        corpo += b"\r\n" + dados + b"\r\n"
    corpo += f"--{fronteira}--\r\n".encode()
    return corpo, f"multipart/form-data; boundary={fronteira}"


def imagem_do_pedido(pedido: httpx.Request) -> bytes:
    """Bytes da parte `imagem` que o gateway mandou ao worker."""
    tipo = pedido.headers["content-type"]
    fronteira = tipo.split("boundary=", 1)[1].strip('"').encode()
    corpo = pedido.content
    inicio = corpo.index(b'name="imagem"')
    inicio = corpo.index(b"\r\n\r\n", inicio) + 4
    fim = corpo.index(b"\r\n--" + fronteira, inicio)
    return corpo[inicio:fim]


@dataclass
class WorkerFalso:
    """Worker de teste por `httpx.MockTransport`; decide a resposta pelo rótulo da imagem.

    `comportamentos` mapeia rótulo → dict com `texto`, `linhas`, `atraso`,
    `status`, `corpo`, `conexao` (True = falha de conexão), `segurar` (espera `liberar`).
    """

    comportamentos: dict[str, dict[str, Any]] = field(default_factory=dict)
    serializar: bool = False
    chamadas: list[dict[str, Any]] = field(default_factory=list)
    em_voo: int = 0
    pico: int = 0
    liberar: asyncio.Event | None = None
    _trava: asyncio.Lock | None = None

    def comportamento(self, imagem: bytes) -> dict[str, Any]:
        for rotulo, comportamento in self.comportamentos.items():
            if rotulo.encode() in imagem:
                return comportamento
        return {}

    async def responder(self, pedido: httpx.Request) -> httpx.Response:
        imagem = imagem_do_pedido(pedido)
        comportamento = self.comportamento(imagem)
        self.chamadas.append(
            {"caminho": pedido.url.path, "autorizacao": pedido.headers.get("authorization"), "imagem": imagem}
        )
        if comportamento.get("conexao"):
            raise httpx.ConnectError("worker fora", request=pedido)
        if self.serializar:
            self._trava = self._trava or asyncio.Lock()
            async with self._trava:
                return await self._processar(comportamento)
        return await self._processar(comportamento)

    async def _processar(self, comportamento: dict[str, Any]) -> httpx.Response:
        self.em_voo += 1
        self.pico = max(self.pico, self.em_voo)
        try:
            if comportamento.get("segurar"):
                self.liberar = self.liberar or asyncio.Event()
                await self.liberar.wait()
            await asyncio.sleep(comportamento.get("atraso", 0))
            if "status" in comportamento:
                return httpx.Response(comportamento["status"], content=comportamento.get("corpo", b""))
            texto = comportamento.get("texto", TEXTO_UTIL)
            corpo = {"texto": texto, "modelo": MODELO, "pesos_sha256": PESOS_SHA256}
            if "linhas" in comportamento:
                # Campo `linhas` da extensão de linhas, com offsets em code points.
                corpo["linhas"] = comportamento["linhas"]
            return httpx.Response(200, json=corpo)
        finally:
            self.em_voo -= 1

    def transporte(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.responder)


def gateway(montar, worker: WorkerFalso | None = None, ambiente: dict[str, str] | None = None, usos: list | None = None):
    """Monta as duas aplicações com o tratador real e o worker de teste."""
    from fuad_ocr.cliente_worker import ClienteWorker
    from fuad_ocr.configuracao import carregar
    from fuad_ocr.ocr import criar_tratador_ocr

    ambiente = ambiente or ambiente_base()
    config = carregar(ambiente)
    worker = worker or WorkerFalso()
    cliente = ClienteWorker(
        config.worker_url,
        config.worker_segredo,
        timeout_conexao_s=config.worker_timeout_conexao_s,
        transporte=worker.transporte(),
    )
    registrar = usos.append if usos is not None else None
    tratador = criar_tratador_ocr(config, cliente, registrar_uso=registrar)
    interna, publica = montar(ambiente, tratador_ocr=tratador)
    return interna, publica, tratador


async def esperar(condicao, limite_s: float = 3.0) -> None:
    fim = time.monotonic() + limite_s
    while not condicao():
        if time.monotonic() > fim:
            raise AssertionError("condição não ocorreu a tempo")
        await asyncio.sleep(0.01)


def p95(tempos: list[float]) -> float:
    ordenados = sorted(tempos)
    return ordenados[max(0, int(round(0.95 * len(ordenados))) - 1)]


__all__ = ["TOKEN_INDEXADOR", "TOKEN_PESQUISA"]
