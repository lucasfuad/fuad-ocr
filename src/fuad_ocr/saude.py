"""Saúde do gateway: `GET /health`, sonda do worker, canário e aviso ao Kuma.

`GET /health` só lê o último estado conhecido, então responde na hora
mesmo com o worker fora. O laço de fundo, a cada `intervalo_s`:

1. sonda o worker em `GET /v1/saude`;
2. com o worker vivo, roda o canário quando o intervalo dele venceu ou quando a
   última rodada falhou;
3. avisa o monitor push do Kuma: `down` depois de N verificações degradadas
   seguidas, `up` nas demais.

O canário passa pelo mesmo `ClienteWorker` e pelas mesmas `Vagas` das páginas dos
consumidores, como o consumidor `_canario`, e toma a vaga só quando nenhuma página
espera. Nada do texto lido sai daqui: só o resultado e uma causa da lista fixa.
A URL do push leva o token do Kuma e nunca vai ao log.

Com `FUAD_OCR_WORKER_PESOS_SHA256` configurado, a sonda é também o
handshake: o modelo e o hash dos pesos do worker são conferidos, e o worker que
não confere fica `divergente` até uma sonda conferir; enquanto isso, ou antes da
primeira sonda, o tratador recusa os pedidos (`admitir`) e cada página lida tem
o modelo conferido (`conferir_modelo`).
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import re
import time
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any
from urllib.parse import urlsplit

import httpx
from fastapi import FastAPI
from fastapi.responses import JSONResponse

from fuad_ocr import canario
from fuad_ocr.aplicacao import Aplicacoes
from fuad_ocr.cliente_worker import ClienteWorker
from fuad_ocr.configuracao import ErroDeConfiguracao, _fracao, _inteiro_positivo, _numero_positivo
from fuad_ocr.erros import ErroGateway
from fuad_ocr.glitchtip import ler_dsn
from fuad_ocr.metricas import MedicaoDoOcr, Metricas
from fuad_ocr.resultado import PaginaLida
from fuad_ocr.vagas import Vagas

registro = logging.getLogger("fuad_ocr.saude")

CONSUMIDOR_DO_CANARIO = "_canario"
ROTA_DA_SONDA = "/v1/saude"
ROTA_DA_PAGINA = "/v1/pagina"
PRAZO_DA_SONDA_S = 5.0
PRAZO_DO_AVISO_S = 5.0
ESPERA_POR_VAGA_S = 0.05
MODELO_PADRAO = "LightOnOCR-2-1B"
_HEX = re.compile(r"[0-9a-f]{32,}")
_SHA256 = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class ConfigSaude:
    intervalo_s: float = 30.0
    canario_intervalo_s: float = 300.0
    canario_prazo_s: float = 60.0
    canario_similaridade: float = 0.9
    alerta_verificacoes: int = 3
    kuma_push_url: str | None = None
    glitchtip_dsn: str | None = None
    worker_modelo: str = MODELO_PADRAO
    worker_pesos_sha256: str | None = None


def carregar_saude(ambiente: Mapping[str, str]) -> ConfigSaude:
    """Lê as variáveis da saúde; o erro cita só o nome da variável, nunca a URL ou o DSN."""
    kuma = ambiente.get("FUAD_OCR_KUMA_PUSH_URL", "").strip() or None
    if kuma is not None:
        partes = urlsplit(kuma)
        if partes.scheme not in ("http", "https") or not partes.hostname or "/api/push/" not in partes.path:
            raise ErroDeConfiguracao("FUAD_OCR_KUMA_PUSH_URL")
    dsn = ambiente.get("FUAD_OCR_GLITCHTIP_DSN", "").strip() or None
    if dsn is not None:
        try:
            ler_dsn(dsn)
        except ValueError:
            raise ErroDeConfiguracao("FUAD_OCR_GLITCHTIP_DSN") from None
    pesos = ambiente.get("FUAD_OCR_WORKER_PESOS_SHA256", "").strip().lower() or None
    if pesos is not None and not _SHA256.fullmatch(pesos):
        raise ErroDeConfiguracao("FUAD_OCR_WORKER_PESOS_SHA256")
    if pesos is None and ambiente.get("FUAD_OCR_AMBIENTE", "").strip() == "producao":
        raise ErroDeConfiguracao("FUAD_OCR_WORKER_PESOS_SHA256")
    padrao = ConfigSaude()
    return ConfigSaude(
        intervalo_s=_numero_positivo(ambiente, "FUAD_OCR_SAUDE_INTERVALO_S", padrao.intervalo_s),
        canario_intervalo_s=_numero_positivo(ambiente, "FUAD_OCR_CANARIO_INTERVALO_S", padrao.canario_intervalo_s),
        canario_prazo_s=_numero_positivo(ambiente, "FUAD_OCR_CANARIO_PRAZO_S", padrao.canario_prazo_s),
        canario_similaridade=_fracao(ambiente, "FUAD_OCR_CANARIO_SIMILARIDADE", padrao.canario_similaridade),
        alerta_verificacoes=_inteiro_positivo(ambiente, "FUAD_OCR_ALERTA_VERIFICACOES", padrao.alerta_verificacoes),
        kuma_push_url=kuma,
        glitchtip_dsn=dsn,
        worker_modelo=ambiente.get("FUAD_OCR_WORKER_MODELO", "").strip() or padrao.worker_modelo,
        worker_pesos_sha256=pesos,
    )


def _agora() -> str:
    return datetime.now(UTC).isoformat()


class Saude:
    def __init__(
        self,
        config: ConfigSaude,
        cliente: ClienteWorker,
        vagas: Vagas,
        metricas: Metricas,
        *,
        pagina: canario.PaginaDoCanario,
        transporte_alerta: httpx.AsyncBaseTransport | None = None,
    ):
        self.config = config
        self.cliente = cliente
        self.vagas = vagas
        self.metricas = metricas
        self.pagina = pagina
        self.transporte_alerta = transporte_alerta
        partes = urlsplit(cliente.url)
        self.endereco = f"{partes.hostname}:{partes.port or (443 if partes.scheme == 'https' else 80)}"
        self.worker_estado = "desconhecido"
        # A conferência é separada da disponibilidade; só uma sonda que confere a
        # liga, e a sonda que não alcança o worker ou a divergência a desligam.
        self.conferido = False
        self.worker_ultima: str | None = None
        self.worker_causa: str | None = None
        self.canario_estado = "pendente"
        self.canario_ultima: str | None = None
        self.canario_causa: str | None = None
        self.em_andamento = False
        self.adiadas = 0
        self.modelo: str | None = None
        self.pesos: str | None = None
        self.seguidas = 0
        self.disparado = False
        self.falhas_kuma = 0
        self.ping_ms: int | None = None
        self._proximo_canario = 0.0
        self._tarefa: asyncio.Task | None = None

    # Estado do worker -----------------------------------------------------------------

    def _worker_ok(self) -> None:
        """Resposta do worker; `divergente` só sai por uma sonda que confere (`_sonda_confere`)."""
        self.worker_ultima = _agora()
        if self.worker_estado != "divergente":
            self.worker_estado, self.worker_causa = "ok", None

    def _worker_fora(self, causa: str) -> None:
        if self.worker_estado != "divergente":
            self.worker_estado, self.worker_causa = "fora", causa

    def _worker_divergente(self, causa: str) -> None:
        self.conferido = False
        if self.worker_estado != "divergente":
            registro.warning("worker_divergente causa=%s", causa)
        self.worker_estado, self.worker_causa = "divergente", causa

    @property
    def conferencia_ativa(self) -> bool:
        return self.config.worker_pesos_sha256 is not None

    def _divergencia(self, modelo: Any, pesos: Any) -> str | None:
        if not self.conferencia_ativa:
            return None
        if modelo != self.config.worker_modelo:
            return "modelo_divergente"
        if not isinstance(pesos, str) or pesos.lower() != self.config.worker_pesos_sha256:
            return "pesos_divergentes"
        return None

    def admitir(self) -> bool:
        """Com o handshake ligado, só um worker conferido pela sonda recebe pedido.

        Um `503` de pedido ou uma página sem conexão deixam o worker `fora`, mas não abrem a
        admissão: só a sonda que confere liga `conferido` de novo.
        """
        return not self.conferencia_ativa or (self.conferido and self.worker_estado != "divergente")

    def conferir_modelo(self, modelo: str, pesos: str) -> bool:
        causa = self._divergencia(modelo, pesos)
        if causa is not None:
            self._worker_divergente(causa)
        return causa is None

    def _modelo_de(self, dados: Any) -> None:
        if not isinstance(dados, dict):
            return
        modelo, pesos = dados.get("modelo"), dados.get("pesos_sha256")
        if isinstance(modelo, str) and modelo and isinstance(pesos, str) and _HEX.fullmatch(pesos.lower()):
            self.modelo, self.pesos = modelo, pesos.lower()

    def motor_indisponivel(self) -> None:
        """Um pedido de consumidor tomou `503`: o worker está fora agora, sem esperar a sonda."""
        self._worker_fora("worker_fora")

    def observar_paginas(self, consumidor: str, paginas: Iterable[PaginaLida]) -> None:
        paginas = list(paginas)
        self.metricas.observar_paginas(consumidor, paginas)
        # Uma página sem motor pesa mais que as lidas antes dela: a falha pode ser a mais recente.
        if any(p.causa == "motor_indisponivel" for p in paginas):
            self._worker_fora("worker_fora")
        elif any(p.estado != "erro" for p in paginas):
            self._worker_ok()

    async def sondar(self) -> None:
        tempos = httpx.Timeout(PRAZO_DA_SONDA_S, connect=self.cliente.timeout_conexao_s)
        inicio = time.monotonic()
        self.ping_ms = None
        try:
            async with httpx.AsyncClient(timeout=tempos, transport=self.cliente.transporte) as http:
                resposta = await asyncio.wait_for(
                    http.get(
                        f"{self.cliente.url}{ROTA_DA_SONDA}", headers={"Authorization": f"Bearer {self.cliente.segredo}"}
                    ),
                    timeout=PRAZO_DA_SONDA_S,
                )
        except (httpx.HTTPError, TimeoutError):
            self.conferido = False
            self._worker_fora("worker_fora")
            return
        self.ping_ms = int((time.monotonic() - inicio) * 1000)
        if resposta.status_code == 200:
            dados: Any = None
            with contextlib.suppress(ValueError):
                dados = json.loads(resposta.content)
            if self.conferencia_ativa:
                if not isinstance(dados, dict):
                    self._worker_divergente("sem_handshake")
                    return
                causa = self._divergencia(dados.get("modelo"), dados.get("pesos_sha256"))
                if causa is not None:
                    self._worker_divergente(causa)
                    return
                self.worker_estado, self.conferido = "ok", True  # a única saída de `divergente`
            self._modelo_de(dados)
            self._worker_ok()
        elif resposta.status_code in (404, 405):
            if self.conferencia_ativa:
                self._worker_divergente("sem_handshake")
            else:
                # Adaptador anterior à Respondeu, então está vivo; a leitura fica com o canário.
                self._worker_ok()
        elif resposta.status_code == 503:
            self.conferido = False
            self._worker_fora("motor_indisponivel")
        elif self.conferencia_ativa:
            self._worker_divergente("resposta_inesperada")
        else:
            self._worker_fora("resposta_inesperada")

    # Canário --------------------------------------------------------------------------

    async def rodar_canario(self) -> str:
        """Uma rodada: `ok`, `falhou` ou `adiada` (sem vaga até o prazo, sem mexer no estado)."""
        laco = asyncio.get_running_loop()
        limite = laco.time() + self.config.canario_prazo_s
        self.em_andamento = True
        try:
            while not self.vagas.tentar_sem_furar_fila(CONSUMIDOR_DO_CANARIO):
                if laco.time() >= limite:
                    self.adiadas += 1
                    self.metricas.canario_rodadas.labels("adiada").inc()
                    registro.info("canario_adiado")
                    return "adiada"
                await asyncio.sleep(ESPERA_POR_VAGA_S)
            try:
                causa = await self._ler_canario(max(0.001, limite - laco.time()))
            finally:
                self.vagas.liberar(CONSUMIDOR_DO_CANARIO)
        finally:
            self.em_andamento = False
        self.canario_ultima = _agora()
        self.canario_estado, self.canario_causa = ("ok", None) if causa is None else ("falhou", causa)
        if causa is not None:
            registro.info("canario_falhou causa=%s", causa)
        self.metricas.canario_rodadas.labels(self.canario_estado).inc()
        return self.canario_estado

    async def _ler_canario(self, prazo_s: float) -> str | None:
        try:
            resposta = await self.cliente.enviar(
                ROTA_DA_PAGINA, prazo_s=prazo_s, files={"imagem": ("canario", self.pagina.png, canario.TIPO)}
            )
        except ErroGateway as erro:
            if erro.status == 503:
                self._worker_fora("worker_fora")
                return "worker_fora"
            return "prazo_esgotado" if erro.status == 504 else "falha_do_motor"
        if resposta.status_code == 503:
            self._worker_fora("motor_indisponivel")
            return "motor_indisponivel"
        self._worker_ok()
        dados = None
        with contextlib.suppress(ValueError):
            dados = json.loads(resposta.content)
        if resposta.status_code != 200 or not isinstance(dados, dict) or not isinstance(dados.get("texto"), str):
            return "falha_do_motor"
        divergencia = self._divergencia(dados.get("modelo"), dados.get("pesos_sha256"))
        if divergencia is not None:
            self._worker_divergente(divergencia)
            return divergencia
        self._modelo_de(dados)
        if not canario.confere(self.pagina.esperado, dados["texto"], minimo=self.config.canario_similaridade):
            return "texto_divergente"
        return None

    # Verificação e alerta -------------------------------------------------------------

    def _causa(self) -> str | None:
        if self.worker_estado == "divergente":
            return "worker_divergente"
        if self.worker_estado != "ok":
            return "worker_fora"
        if self.canario_estado == "falhou":
            return "canario_falhou"
        return None

    async def verificar(self) -> None:
        await self.sondar()
        vencido = time.monotonic() >= self._proximo_canario
        if self.worker_estado == "ok" and (vencido or self.canario_estado == "falhou"):
            if vencido:
                self._proximo_canario = time.monotonic() + self.config.canario_intervalo_s
            await self.rodar_canario()
        await self.avisar()

    async def avisar(self) -> None:
        causa = self._causa()
        self.seguidas = self.seguidas + 1 if causa else 0
        alerta = causa is not None and self.seguidas >= self.config.alerta_verificacoes
        if alerta and not self.disparado:
            self.disparado = True
            registro.warning("alerta_disparado causa=%s", causa)
        elif causa is None and self.disparado:
            self.disparado = False
            registro.warning("alerta_recuperado")
        if self.config.kuma_push_url is None:
            return
        parametros = {"status": "down" if alerta else "up", "msg": causa or "ok"}
        if self.ping_ms is not None:
            parametros["ping"] = str(self.ping_ms)
        try:
            async with httpx.AsyncClient(timeout=PRAZO_DO_AVISO_S, transport=self.transporte_alerta) as http:
                resposta = await asyncio.wait_for(
                    http.get(self.config.kuma_push_url, params=parametros), timeout=PRAZO_DO_AVISO_S
                )
            if resposta.status_code >= 300:
                raise httpx.HTTPStatusError("kuma", request=resposta.request, response=resposta)
        except (httpx.HTTPError, TimeoutError) as erro:
            self.falhas_kuma += 1
            registro.info("aviso_ao_kuma_falhou tipo=%s", type(erro).__name__)

    # Laço e rota ----------------------------------------------------------------------

    async def _laco(self) -> None:
        while True:
            try:
                await self.verificar()
            except Exception as erro:  # noqa: BLE001 — o laço de saúde não para
                registro.error("verificacao_falhou tipo=%s", type(erro).__name__)
            await asyncio.sleep(self.config.intervalo_s)

    def iniciar(self) -> None:
        if self._tarefa is None:
            self._tarefa = asyncio.get_running_loop().create_task(self._laco())

    async def parar(self) -> None:
        if self._tarefa is not None:
            self._tarefa.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await self._tarefa
            self._tarefa = None

    def resumo(self) -> tuple[dict[str, Any], int]:
        causa = self._causa()
        corpo = {
            "estado": "degradado" if causa else "ok",
            "gateway": "ok",
            "worker": {
                "estado": self.worker_estado,
                "endereco": self.endereco,
                "ultima_resposta": self.worker_ultima,
                "causa": self.worker_causa,
            },
            "canario": {
                "estado": self.canario_estado,
                "ultima_leitura": self.canario_ultima,
                "causa": self.canario_causa,
                "em_andamento": self.em_andamento,
                "adiadas": self.adiadas,
            },
            "modelo": self.modelo,
            "pesos_sha256": self.pesos,
        }
        return corpo, 503 if causa else 200

    async def rota(self) -> JSONResponse:
        corpo, status = self.resumo()
        return JSONResponse(corpo, status_code=status, headers={"Cache-Control": "no-store"})


def instalar_saude(
    apps: Aplicacoes,
    cliente: ClienteWorker,
    tratador: Any,
    config: ConfigSaude,
    *,
    transporte_alerta: httpx.AsyncBaseTransport | None = None,
    relator: Any = None,
    pagina: canario.PaginaDoCanario | None = None,
    fila_de_uso: Any = None,
) -> Saude:
    """Liga saúde e métricas ao gateway: rotas só na escuta interna, medição nas duas."""
    # O `httpx` registra cada pedido em INFO com a URL inteira, e a URL do push leva o token.
    logging.getLogger("httpx").setLevel(logging.WARNING)
    metricas = Metricas(tratador.vagas, relator=relator, fila_de_uso=fila_de_uso)
    saude = Saude(
        config, cliente, tratador.vagas, metricas, pagina=pagina or canario.carregar(), transporte_alerta=transporte_alerta
    )
    metricas.fonte = saude
    tratador.observar = saude.observar_paginas
    tratador.admitir = saude.admitir
    tratador.conferir_modelo = saude.conferir_modelo
    for app in (apps.interna, apps.publica):
        app.add_middleware(MedicaoDoOcr, metricas=metricas, ao_motor_indisponivel=saude.motor_indisponivel)
    apps.interna.add_api_route("/health", saude.rota, methods=["GET"], include_in_schema=False)
    apps.interna.add_api_route("/metrics", metricas.rota, methods=["GET"], include_in_schema=False)
    apps.interna.state.saude = saude
    _ligar_ao_ciclo(apps.interna, saude)
    return saude


def _ligar_ao_ciclo(app: FastAPI, saude: Saude) -> None:
    anterior: Callable = app.router.lifespan_context

    @contextlib.asynccontextmanager
    async def ciclo(aplicacao: FastAPI):
        async with anterior(aplicacao) as estado:
            saude.iniciar()
            try:
                yield estado
            finally:
                await saude.parar()

    app.router.lifespan_context = ciclo
