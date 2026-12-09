"""`GET /metrics` do gateway: texto do Prometheus, sem conteúdo.

O único rótulo que vem do pedido é o id do consumidor (`app-web`,
`indexador`...), nunca o escritório nem o token. Vagas, estado do worker e do
canário, modelo e falhas de envio são lidos na hora da coleta.
"""

from __future__ import annotations

import json
import time
from collections.abc import Callable, Iterable
from typing import Any

from fastapi.responses import Response
from prometheus_client import CONTENT_TYPE_LATEST, CollectorRegistry, Counter, Histogram, generate_latest
from prometheus_client.core import CounterMetricFamily, GaugeMetricFamily, Metric
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from fuad_ocr.resultado import PaginaLida
from fuad_ocr.vagas import Vagas

ROTA_OCR = "/v1/ocr"
CODIGOS_DE_RECUSA = frozenset({413, 429, 503})
SEM_CONSUMIDOR = "-"
LIMITE_DO_ENVELOPE = 4096
BALDES_DA_PAGINA = (0.5, 1, 2, 3, 5, 8, 13, 20, 30, 60, 90, 120)
BALDES_DO_PEDIDO = (1, 2, 5, 10, 20, 30, 60, 90, 120, 180)


class Metricas:
    """Registro próprio de um gateway; `fonte` (a `Saude`) e `relator` alimentam o coletor."""

    def __init__(self, vagas: Vagas, *, relator: Any = None, fila_de_uso: Any = None):
        self.vagas = vagas
        self.relator = relator
        self.fila_de_uso = fila_de_uso
        self.fonte: Any = None
        self.registro = CollectorRegistry()
        self.paginas = Counter(
            "fuad_ocr_paginas", "Páginas lidas por consumidor e estado.", ["consumidor", "estado"], registry=self.registro
        )
        self.pagina_segundos = Histogram(
            "fuad_ocr_pagina_segundos", "Latência por página.", ["consumidor"], buckets=BALDES_DA_PAGINA, registry=self.registro
        )
        self.pedido_segundos = Histogram(
            "fuad_ocr_pedido_segundos", "Latência por pedido atendido.", ["consumidor"], buckets=BALDES_DO_PEDIDO, registry=self.registro
        )
        self.recusas = Counter(
            "fuad_ocr_recusas", "Pedidos recusados por código.", ["consumidor", "codigo"], registry=self.registro
        )
        self.canario_rodadas = Counter(
            "fuad_ocr_canario_rodadas", "Rodadas do canário por resultado.", ["resultado"], registry=self.registro
        )
        self.registro.register(_Coletor(self))

    def observar_paginas(self, consumidor: str, paginas: Iterable[PaginaLida]) -> None:
        for pagina in paginas:
            self.paginas.labels(consumidor, pagina.estado).inc()
            self.pagina_segundos.labels(consumidor).observe(pagina.tempo_ms / 1000)

    async def rota(self) -> Response:
        return Response(generate_latest(self.registro), media_type=CONTENT_TYPE_LATEST)


class _Coletor:
    def __init__(self, metricas: Metricas):
        self.metricas = metricas

    def describe(self) -> list[Metric]:
        return []

    def collect(self) -> Iterable[Metric]:
        vagas = self.metricas.vagas
        em_uso = GaugeMetricFamily("fuad_ocr_vagas_em_uso", "Vagas da GPU em uso por consumidor.", labels=["consumidor"])
        for consumidor, quantas in sorted(vagas.por_consumidor().items()):
            em_uso.add_metric([consumidor], quantas)
        yield em_uso
        yield GaugeMetricFamily("fuad_ocr_vagas_em_uso_total", "Vagas da GPU em uso.", value=vagas.em_uso_total)
        yield GaugeMetricFamily("fuad_ocr_vagas_limite_total", "Vagas da GPU.", value=vagas.total)
        yield GaugeMetricFamily("fuad_ocr_vagas_limite_por_consumidor", "Vagas por consumidor.", value=vagas.parte)

        fonte = self.metricas.fonte
        worker_ok = fonte is not None and fonte.worker_estado == "ok"
        canario_ok = fonte is not None and fonte.canario_estado == "ok"
        yield GaugeMetricFamily("fuad_ocr_worker_disponivel", "Worker respondendo (1) ou não (0).", value=int(worker_ok))
        yield GaugeMetricFamily("fuad_ocr_canario_ok", "Última rodada do canário conferiu (1) ou não (0).", value=int(canario_ok))
        if fonte is not None and fonte.modelo and fonte.pesos:
            info = GaugeMetricFamily("fuad_ocr_modelo_info", "Modelo e hash dos pesos em uso.", labels=["modelo", "pesos_sha256"])
            info.add_metric([fonte.modelo, fonte.pesos], 1)
            yield info

        falhas = CounterMetricFamily("fuad_ocr_envios_falhos", "Avisos e eventos que não chegaram ao destino.", labels=["destino"])
        falhas.add_metric(["kuma"], fonte.falhas_kuma if fonte is not None else 0)
        falhas.add_metric(["glitchtip"], self.metricas.relator.falhas if self.metricas.relator is not None else 0)
        yield falhas

        if self.metricas.fila_de_uso is not None:
            yield GaugeMetricFamily(
                "fuad_ocr_uso_pendentes",
                "Eventos de uso na fila local, ainda não entregues.",
                value=self.metricas.fila_de_uso.pendentes(),
            )


def _codigo(envelope: bytes) -> str | None:
    """Campo `erro` do envelope de erro; nunca lê outro campo."""
    try:
        dados = json.loads(envelope)
    except ValueError:
        return None
    return dados.get("erro") if isinstance(dados, dict) else None


class MedicaoDoOcr:
    """ASGI: conta as recusas e mede os pedidos atendidos do `POST /v1/ocr`, por consumidor.

    O consumidor vem de `scope["state"]`, onde a autenticação o deixa. Só o `503` com
    `motor_indisponivel` no envelope avisa a saúde na hora (`ao_motor_indisponivel`);
    o `503 validacao_indisponivel` do Painel fora não diz nada do worker.
    """

    def __init__(self, app: ASGIApp, metricas: Metricas, ao_motor_indisponivel: Callable[[], None] | None = None):
        self.app = app
        self.metricas = metricas
        self.ao_motor_indisponivel = ao_motor_indisponivel

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http" or scope.get("method") != "POST" or scope.get("path") != ROTA_OCR:
            await self.app(scope, receive, send)
            return
        inicio = time.monotonic()
        status = 500
        envelope = b""

        async def enviar(mensagem: Message) -> None:
            nonlocal status, envelope
            if mensagem["type"] == "http.response.start":
                status = mensagem["status"]
            elif mensagem["type"] == "http.response.body" and status == 503 and len(envelope) < LIMITE_DO_ENVELOPE:
                envelope += mensagem.get("body", b"")[:LIMITE_DO_ENVELOPE]
            await send(mensagem)

        try:
            await self.app(scope, receive, enviar)
        finally:
            consumidor = scope.get("state", {}).get("consumidor") or SEM_CONSUMIDOR
            if status in CODIGOS_DE_RECUSA:
                self.metricas.recusas.labels(consumidor, str(status)).inc()
                if status == 503 and self.ao_motor_indisponivel is not None and _codigo(envelope) == "motor_indisponivel":
                    self.ao_motor_indisponivel()
            elif status == 200:
                self.metricas.pedido_segundos.labels(consumidor).observe(time.monotonic() - inicio)
