"""Apoio dos testes da Worker com sonda e canário, Kuma e GlitchTip falsos.

Nada aqui é página real: o canário é a página sintética versionada, as outras
imagens são as de `apoio_ocr` (só cabeçalho e rótulo) e os textos são inventados.
"""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx
import pytest

from apoio_ocr import MODELO, PESOS_SHA256, WorkerFalso, imagem_do_pedido
from conftest import ambiente_base

MARCADOR = "MARCADOR-UNICO-0007-c4e1"
ESCRITORIO = "0190f0c2-0000-7000-8000-00000000e507"  # UUID desde a
CANARIO = Path(__file__).resolve().parent.parent / "src" / "fuad_ocr" / "canario"
PAGINA_DO_CANARIO = (CANARIO / "pagina.png").read_bytes()
TEXTO_DO_CANARIO = (CANARIO / "esperado.txt").read_text(encoding="utf-8")
KUMA_URL = "https://status.example.com/api/push/tokendekuma0007" + "k" * 16
DSN = "https://chavepublica0007@errors.example.com/42"


@dataclass
class WorkerComSaude(WorkerFalso):
    """`WorkerFalso` que também responde a sonda `GET /v1/saude` e ao canário.

    `sonda`: `ok`, `fora` (falha de conexão), `503`, `404` ou `segurar` (não responde).
    `canario`: comportamento da página do canário (`texto`, `atraso`, `status`,
    `conexao`, `segurar`), no formato do `WorkerFalso`.
    """

    sonda: str = "ok"
    canario: dict[str, Any] = field(default_factory=dict)
    sondas: int = 0
    canarios: int = 0
    liberar_canario: asyncio.Event | None = None

    def desligar(self) -> None:
        self.sonda = "fora"
        self.comportamentos = {"": {"conexao": True}}
        self.canario = {"conexao": True}

    def ligar(self) -> None:
        self.sonda = "ok"
        self.comportamentos = {}
        self.canario = {}

    async def responder(self, pedido: httpx.Request) -> httpx.Response:
        if pedido.method == "GET" and pedido.url.path == "/v1/saude":
            self.sondas += 1
            if self.sonda == "fora":
                raise httpx.ConnectError("worker fora", request=pedido)
            if self.sonda == "segurar":
                await asyncio.sleep(30)
            if self.sonda == "503":
                return httpx.Response(503, json={"erro": "motor_indisponivel"})
            if self.sonda == "404":
                return httpx.Response(404, json={"detail": "Not Found"})
            return httpx.Response(200, json={"pronto": True, "modelo": MODELO, "pesos_sha256": PESOS_SHA256})
        if imagem_do_pedido(pedido) == PAGINA_DO_CANARIO:
            self.canarios += 1
            if self.canario.get("conexao"):
                raise httpx.ConnectError("worker fora", request=pedido)
            if self.canario.get("segurar"):
                self.liberar_canario = self.liberar_canario or asyncio.Event()
                self.em_voo += 1
                try:
                    await self.liberar_canario.wait()
                finally:
                    self.em_voo -= 1
            return await self._processar({"texto": TEXTO_DO_CANARIO, **{k: v for k, v in self.canario.items() if k != "segurar"}})
        return await super().responder(pedido)


@dataclass
class KumaFalso:
    """Monitor push falso: guarda os parâmetros de cada aviso."""

    avisos: list[dict[str, str]] = field(default_factory=list)
    urls: list[str] = field(default_factory=list)
    falhar: bool = False

    async def responder(self, pedido: httpx.Request) -> httpx.Response:
        self.urls.append(str(pedido.url))
        if self.falhar:
            raise httpx.ConnectError("kuma fora", request=pedido)
        self.avisos.append(dict(pedido.url.params))
        return httpx.Response(200, json={"ok": True})

    def transporte(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.responder)

    @property
    def estados(self) -> list[str]:
        return [aviso.get("status", "") for aviso in self.avisos]


@dataclass
class GlitchtipFalso:
    """GlitchTip falso (cliente síncrono, na thread do relator): guarda envelopes e cabeçalhos."""

    envelopes: list[bytes] = field(default_factory=list)
    cabecalhos: list[dict[str, str]] = field(default_factory=list)
    urls: list[str] = field(default_factory=list)
    falhar: bool = False
    atraso: float = 0.0

    def responder(self, pedido: httpx.Request) -> httpx.Response:
        if self.atraso:
            time.sleep(self.atraso)
        if self.falhar:
            raise httpx.ConnectError("glitchtip fora", request=pedido)
        self.envelopes.append(pedido.read())
        self.cabecalhos.append(dict(pedido.headers))
        self.urls.append(str(pedido.url))
        return httpx.Response(200, json={"id": "evento"})

    def transporte(self) -> httpx.MockTransport:
        return httpx.MockTransport(self.responder)

    def eventos(self) -> list[dict[str, Any]]:
        return [json.loads(envelope.split(b"\n")[2]) for envelope in self.envelopes]


@dataclass
class Operacao:
    interna: httpx.AsyncClient
    publica: httpx.AsyncClient
    saude: Any
    relator: Any
    worker: WorkerComSaude
    kuma: KumaFalso | None
    glitchtip: GlitchtipFalso | None


@pytest.fixture
def montar_operacao(painel):
    """Gateway completo (`criar_gateway`) com o worker de teste, o Kuma e o GlitchTip falsos."""
    from fuad_ocr.configuracao import carregar
    from fuad_ocr.glitchtip import RelatorGlitchtip
    from fuad_ocr.ocr import criar_gateway
    from fuad_ocr.saude import carregar_saude

    relatores: list[Any] = []

    def _montar(
        worker: WorkerComSaude | None = None,
        *,
        kuma: KumaFalso | None = None,
        glitchtip: GlitchtipFalso | None = None,
        **variaveis: str,
    ) -> Operacao:
        worker = worker or WorkerComSaude()
        if kuma is not None:
            variaveis.setdefault("FUAD_OCR_KUMA_PUSH_URL", KUMA_URL)
        if glitchtip is not None:
            variaveis.setdefault("FUAD_OCR_GLITCHTIP_DSN", DSN)
        ambiente = ambiente_base(**variaveis)
        config = carregar(ambiente)
        config_saude = carregar_saude(ambiente)
        relator = None
        if glitchtip is not None:
            relator = RelatorGlitchtip(config_saude.glitchtip_dsn, ambiente=config.ambiente, transporte=glitchtip.transporte())
            relator.instalar()
            relatores.append(relator)
        apps = criar_gateway(
            config,
            cliente_painel=httpx.AsyncClient(transport=painel.transporte()),
            transporte_worker=worker.transporte(),
            saude=config_saude,
            transporte_alerta=kuma.transporte() if kuma is not None else None,
            relator=relator,
        )
        interna = httpx.AsyncClient(transport=httpx.ASGITransport(app=apps.interna), base_url="http://fuad-ocr-gateway:8080")
        publica = httpx.AsyncClient(transport=httpx.ASGITransport(app=apps.publica), base_url="https://ocr.staging.example.com")
        return Operacao(interna, publica, apps.interna.state.saude, relator, worker, kuma, glitchtip)

    yield _montar
    for relator in relatores:
        relator.fechar()


def valor(texto: str, nome: str, **rotulos: str) -> float | None:
    """Valor da amostra `nome` com exatamente esses rótulos no texto do `/metrics`."""
    from prometheus_client.parser import text_string_to_metric_families

    for familia in text_string_to_metric_families(texto):
        for amostra in familia.samples:
            if amostra.name == nome and dict(amostra.labels) == rotulos:
                return amostra.value
    return None


async def cronometrar(chamada) -> tuple[Any, float]:
    inicio = time.monotonic()
    resultado = await chamada
    return resultado, time.monotonic() - inicio
