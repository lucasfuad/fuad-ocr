"""Apoio dos testes da Pesos falsos, vLLM falso, detector falso e o adaptador em ASGI.

Nada aqui é página real: as imagens são as sintéticas de `apoio_ocr` (só cabeçalho e
rótulo), os pesos são arquivos pequenos e o vLLM falso responde pelo rótulo da imagem.
"""

from __future__ import annotations

import asyncio
import base64
import hashlib
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

from apoio_ocr import MODELO, multipart_manual, png

SEGREDO = "segredo-do-canal-" + "s" * 32
GATEWAY = "198.51.100.203"
OUTRO_NO = "198.51.100.204"
ESCUTA = "192.0.2.2:8100"
TEXTO_DO_MOTOR = (
    "# Página sintética\n\n"
    "Primeira linha do texto da página sintética, com letras suficientes para a régua.\n"
    "Segunda linha do texto da página sintética, também longa o bastante para o app cliente.\n"
)

ARQUIVOS_DOS_PESOS = {
    "lightonocr/config.json": b'{"architectures": ["Sintetico"]}',
    "lightonocr/model.safetensors": b"\x00" * 4096 + b"pesos-sinteticos",
    "lightonocr/tokenizer.json": b'{"versao": 1}',
    "detector/inference.json": b'{"detector": "sintetico"}',
    "detector/inference.pdiparams": b"\x01" * 512,
}


def manifesto_de(arquivos: dict[str, bytes]) -> bytes:
    """`SHA256SUMS` no formato do `sha256sum`, calculado aqui sem o código de produção."""
    linhas = [f"{hashlib.sha256(dados).hexdigest()}  {nome}\n" for nome, dados in sorted(arquivos.items())]
    return "".join(linhas).encode()


def pesos_falsos(raiz: Path, arquivos: dict[str, bytes] | None = None) -> tuple[Path, str]:
    """Volume de pesos falso com o manifesto e a âncora (SHA-256 do manifesto)."""
    arquivos = dict(ARQUIVOS_DOS_PESOS if arquivos is None else arquivos)
    pesos = raiz / "pesos"
    for nome, dados in arquivos.items():
        caminho = pesos / nome
        caminho.parent.mkdir(parents=True, exist_ok=True)
        caminho.write_bytes(dados)
    manifesto = manifesto_de(arquivos)
    (pesos / "SHA256SUMS").write_bytes(manifesto)
    return pesos, hashlib.sha256(manifesto).hexdigest()


def ambiente_worker(pesos: Path, ancora: str, **extra: str) -> dict[str, str]:
    base = {
        "FUAD_OCR_WORKER_SEGREDO": SEGREDO,
        "FUAD_OCR_GATEWAY_ENDERECO": GATEWAY,
        "FUAD_OCR_WORKER_ESCUTA": ESCUTA,
        "FUAD_OCR_VLLM_URL": "http://127.0.0.1:8000",
        "FUAD_OCR_PESOS_DIR": str(pesos),
        "FUAD_OCR_PESOS_SHA256": ancora,
        "FUAD_OCR_DETECTOR_LIGADO": "1",
    }
    base.update(extra)
    return base


def tokens_de(texto: str) -> list[dict[str, Any]]:
    """Tokens no formato de `choices[0].logprobs.content` do vLLM: pedaços de até 3 caracteres."""
    pedacos = [texto[i : i + 3] for i in range(0, len(texto), 3)]
    return [{"token": p, "logprob": -0.01, "bytes": list(p.encode())} for p in pedacos]


def imagem_do_vllm(corpo: dict[str, Any]) -> bytes:
    url = corpo["messages"][0]["content"][0]["image_url"]["url"]
    return base64.b64decode(url.split(",", 1)[1])


@dataclass
class VllmFalso:
    """vLLM falso por `httpx.MockTransport`: `/health` e `/v1/chat/completions`.

    `comportamentos` mapeia rótulo da imagem → dict com `texto`, `status`, `corpo`,
    `conexao` (falha de conexão), `atraso` e `sem_logprobs`.
    """

    comportamentos: dict[str, dict[str, Any]] = field(default_factory=dict)
    pronto: bool = True
    pedidos: list[dict[str, Any]] = field(default_factory=list)
    urls: list[str] = field(default_factory=list)
    em_voo: int = 0
    pico: int = 0

    def comportamento(self, imagem: bytes) -> dict[str, Any]:
        for rotulo, comportamento in self.comportamentos.items():
            if rotulo.encode() in imagem:
                return comportamento
        return {}

    async def responder(self, pedido: httpx.Request) -> httpx.Response:
        self.urls.append(str(pedido.url))
        if pedido.url.path == "/health":
            return httpx.Response(200 if self.pronto else 503)
        if pedido.url.path != "/v1/chat/completions":
            return httpx.Response(404)
        corpo = json.loads(pedido.content)
        self.pedidos.append(corpo)
        comportamento = self.comportamento(imagem_do_vllm(corpo))
        if comportamento.get("conexao"):
            raise httpx.ConnectError("vLLM fora", request=pedido)
        self.em_voo += 1
        self.pico = max(self.pico, self.em_voo)
        try:
            await asyncio.sleep(comportamento.get("atraso", 0))
        finally:
            self.em_voo -= 1
        if "status" in comportamento:
            return httpx.Response(comportamento["status"], content=comportamento.get("corpo", b"{}"))
        texto = comportamento.get("texto", TEXTO_DO_MOTOR)
        escolha: dict[str, Any] = {"index": 0, "message": {"role": "assistant", "content": texto}, "finish_reason": "stop"}
        if not comportamento.get("sem_logprobs"):
            escolha["logprobs"] = {"content": tokens_de(texto)}
        return httpx.Response(200, json={"id": "cmpl-teste", "model": MODELO, "choices": [escolha]})

    def transporte(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.responder)


@dataclass
class DetectorFalso:
    """Detector falso: devolve um polígono por linha do texto do motor, em pixels."""

    chamadas: int = 0
    falhar: bool = False

    def __call__(self, dados: bytes) -> list[list[list[int]]]:
        self.chamadas += 1
        if self.falhar:
            raise RuntimeError("falha do detector com conteúdo que não pode ir ao log")
        return [[[80, 60], [700, 60], [700, 110], [80, 110]], [[80, 200], [900, 200], [900, 240], [80, 240]]]


def montar_adaptador(ambiente: dict[str, str], vllm: VllmFalso, detector=None, *, origem: str = GATEWAY):
    """Adaptador real com o vLLM falso; devolve (cliente httpx com a origem escolhida, app, âncora)."""
    from fuad_ocr.worker.aplicacao import criar_aplicacao
    from fuad_ocr.worker.configuracao import carregar_worker
    from fuad_ocr.worker.motor import MotorVllm
    from fuad_ocr.worker.pesos import conferir_pesos

    config = carregar_worker(ambiente)
    ancora = conferir_pesos(config.pesos_dir, config.pesos_sha256, config.pesos_manifesto)
    motor = MotorVllm(
        config.vllm_url, config.modelo, max_tokens=config.max_tokens, prazo_s=config.prazo_s, transporte=vllm.transporte()
    )
    app = criar_aplicacao(config, motor, detector, pesos_sha256=ancora)
    cliente = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app, client=(origem, 41234)), base_url="http://192.0.2.2:8100"
    )
    return cliente, app, ancora


def pagina(dados: bytes | None = None, tipo: str = "image/png", rotulo: str = "") -> tuple[bytes, dict[str, str]]:
    """Corpo `multipart/form-data` com a parte `imagem` e os cabeçalhos do gateway."""
    dados = png(1000, 1400, rotulo) if dados is None else dados
    corpo, tipo_do_corpo = multipart_manual([("imagem", tipo, dados)])
    return corpo, {"content-type": tipo_do_corpo, "authorization": f"Bearer {SEGREDO}"}
