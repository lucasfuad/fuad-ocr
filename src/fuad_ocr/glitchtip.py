"""Erros do gateway ao GlitchTip, por um cliente próprio mínimo.

Um `logging.Handler` no logger `fuad_ocr` transforma cada registro WARNING ou acima
num evento do envelope do Sentry. O evento leva só o que o registro já tem de
metadados (a mensagem formatada), o tipo da exceção e a pilha com arquivo, função
e linha: nunca o texto da exceção, variáveis locais, linhas de código, pedido,
cabeçalhos ou endereço. O envio sai numa thread com fila limitada, então o pedido
nunca espera o GlitchTip; fila cheia ou envio que falha só somam em `falhas`.
"""

from __future__ import annotations

import json
import logging
import queue
import sys
import threading
import time
import traceback
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from importlib.metadata import PackageNotFoundError, version
from typing import Any
from urllib.parse import urlsplit

import httpx

LOGGER_DO_GATEWAY = "fuad_ocr"
CLIENTE = "fuad-ocr"
PRAZO_DO_ENVIO_S = 5.0
TAMANHO_DA_FILA = 100
MAXIMO_DE_QUADROS = 50
NIVEIS = {logging.WARNING: "warning", logging.ERROR: "error", logging.CRITICAL: "fatal"}


@dataclass(frozen=True)
class Destino:
    url: str
    chave: str


def ler_dsn(dsn: str) -> Destino:
    """`https://<chave>@<host>/<projeto>` → endereço do envelope e chave; `ValueError` se malformado."""
    partes = urlsplit(dsn.strip())
    caminho, _, projeto = partes.path.rstrip("/").rpartition("/")
    if partes.scheme not in ("http", "https") or not partes.hostname or not partes.username or not projeto:
        raise ValueError("dsn")
    porta = f":{partes.port}" if partes.port else ""
    return Destino(f"{partes.scheme}://{partes.hostname}{porta}{caminho}/api/{projeto}/envelope/", partes.username)


def _versao() -> str:
    try:
        return version("fuad-ocr")
    except PackageNotFoundError:
        return "desconhecida"


def _arquivo(caminho: str) -> str:
    """Caminho a partir do pacote (`fuad_ocr/ocr.py`); fora dele, só o nome do arquivo."""
    normalizado = caminho.replace("\\", "/")
    _, achou, resto = normalizado.rpartition("/fuad_ocr/")
    return f"fuad_ocr/{resto}" if achou else normalizado.rsplit("/", 1)[-1]


class RelatorGlitchtip(logging.Handler):
    def __init__(
        self,
        dsn: str,
        *,
        ambiente: str,
        transporte: httpx.BaseTransport | None = None,
        tamanho_da_fila: int = TAMANHO_DA_FILA,
    ):
        super().__init__(level=logging.WARNING)
        self.destino = ler_dsn(dsn)
        self.ambiente = ambiente
        self.transporte = transporte
        self.versao = f"{CLIENTE}@{_versao()}"
        self.cliente = f"{CLIENTE}/{_versao()}"
        self.falhas = 0
        self._trava = threading.Lock()
        self._fila: queue.Queue[dict[str, Any] | None] = queue.Queue(maxsize=tamanho_da_fila)
        self._thread = threading.Thread(target=self._enviar_sempre, name="fuad-ocr-glitchtip", daemon=True)
        self._thread.start()

    def instalar(self) -> None:
        logging.getLogger(LOGGER_DO_GATEWAY).addHandler(self)

    def fechar(self) -> None:
        logging.getLogger(LOGGER_DO_GATEWAY).removeHandler(self)
        try:
            self._fila.put(None, timeout=PRAZO_DO_ENVIO_S)
        except queue.Full:
            pass
        self._thread.join(timeout=PRAZO_DO_ENVIO_S)
        self.close()

    def esperar(self, prazo_s: float) -> bool:
        """Espera a fila esvaziar (testes e desligamento); `False` se o prazo acabar antes."""
        fim = time.monotonic() + prazo_s
        while self._fila.unfinished_tasks:
            if time.monotonic() > fim:
                return False
            time.sleep(0.01)
        return True

    def emit(self, registro: logging.LogRecord) -> None:
        try:
            evento = self._evento(registro)
            self._fila.put_nowait(evento)
        except Exception:  # noqa: BLE001 — fila cheia ou evento que não montou: nunca derruba o pedido
            self._contar_falha()

    def _contar_falha(self) -> None:
        with self._trava:
            self.falhas += 1

    def _evento(self, registro: logging.LogRecord) -> dict[str, Any]:
        evento: dict[str, Any] = {
            "event_id": uuid.uuid4().hex,
            "timestamp": datetime.now(UTC).isoformat(),
            "platform": "python",
            "level": NIVEIS.get(registro.levelno, "error"),
            "logger": registro.name,
            "message": {"formatted": registro.getMessage()},
            "release": self.versao,
            "environment": self.ambiente,
            "tags": {"servico": "gateway"},
        }
        tipo, _, pilha = registro.exc_info or (None, None, None)
        if tipo is None and registro.levelno >= logging.ERROR:
            # `RegistroDeAcesso` registra dentro do `except`, sem `exc_info`, para o rastro
            # não ir ao log: a exceção em curso dá o tipo e a pilha, nunca o texto.
            tipo, _, pilha = sys.exc_info()
        if tipo is not None:
            # `walk_tb` só lê código, nome e linha de cada quadro: nem variáveis nem o fonte.
            quadros = [
                {"filename": _arquivo(quadro.f_code.co_filename), "function": quadro.f_code.co_name, "lineno": linha}
                for quadro, linha in traceback.walk_tb(pilha)
            ][-MAXIMO_DE_QUADROS:]
            evento["exception"] = {"values": [{"type": tipo.__name__, "stacktrace": {"frames": quadros}}]}
        return evento

    def _enviar_sempre(self) -> None:
        with httpx.Client(transport=self.transporte, timeout=PRAZO_DO_ENVIO_S) as http:
            while True:
                evento = self._fila.get()
                try:
                    if evento is None:
                        return
                    self._enviar(http, evento)
                except Exception:  # noqa: BLE001 — GlitchTip fora conta e segue
                    self._contar_falha()
                finally:
                    self._fila.task_done()

    def _enviar(self, http: httpx.Client, evento: dict[str, Any]) -> None:
        corpo = b"\n".join(
            json.dumps(parte, ensure_ascii=False).encode()
            for parte in ({"event_id": evento["event_id"]}, {"type": "event"}, evento)
        )
        resposta = http.post(
            self.destino.url,
            content=corpo,
            headers={
                "Content-Type": "application/x-sentry-envelope",
                "X-Sentry-Auth": f"Sentry sentry_version=7, sentry_client={self.cliente}, sentry_key={self.destino.chave}",
            },
        )
        if resposta.status_code >= 300:
            self._contar_falha()
