"""Registro de acesso só por metadados: nunca corpo, token nem cabeçalho de autenticação."""

from __future__ import annotations

import json
import logging
import time
import uuid

from starlette.types import ASGIApp, Message, Receive, Scope, Send

from fuad_ocr.erros import MENSAGENS

acesso = logging.getLogger("fuad_ocr.acesso")
erros = logging.getLogger("fuad_ocr.erros")


class RegistroDeAcesso:
    """Middleware ASGI: abre a correlação, registra metadados e contém qualquer exceção.

    Uma exceção não tratada vira `500 erro_interno` aqui dentro e não sobe ao
    servidor, que imprimiria o rastro com a mensagem (e talvez o corpo).
    """

    def __init__(self, app: ASGIApp):
        self.app = app

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return
        estado = scope.setdefault("state", {})
        correlacao = estado.setdefault("correlacao", uuid.uuid4().hex)
        inicio = time.monotonic()
        status = 500
        iniciada = False

        async def enviar(mensagem: Message) -> None:
            nonlocal status, iniciada
            if mensagem["type"] == "http.response.start":
                status, iniciada = mensagem["status"], True
                mensagem.setdefault("headers", []).append((b"x-correlacao", correlacao.encode()))
            await send(mensagem)

        try:
            await self.app(scope, receive, enviar)
        except Exception as erro:  # noqa: BLE001 — fronteira final do pedido
            erros.error("erro_interno tipo=%s correlacao=%s", type(erro).__name__, correlacao)
            if not iniciada:
                corpo = json.dumps(
                    {"erro": "erro_interno", "mensagem": MENSAGENS["erro_interno"], "correlacao": correlacao}
                ).encode()
                await enviar(
                    {
                        "type": "http.response.start",
                        "status": 500,
                        "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(corpo)).encode())],
                    }
                )
                await enviar({"type": "http.response.body", "body": corpo})
        finally:
            rota = scope.get("route")
            acesso.info(
                "metodo=%s rota=%s status=%d duracao_ms=%d consumidor=%s correlacao=%s",
                scope.get("method", "-"),
                getattr(rota, "path", None) or "desconhecida",
                status,
                int((time.monotonic() - inicio) * 1000),
                estado.get("consumidor", "-"),
                correlacao,
            )
