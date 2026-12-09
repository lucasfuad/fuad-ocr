"""Cliente do gateway para o worker: conexão curta, leitura limitada só pelo prazo do pedido."""

from __future__ import annotations

import asyncio
from typing import Any

import httpx

from fuad_ocr.erros import ErroGateway

RETRY_AFTER_S = "30"


class ClienteWorker:
    """Notebook dormindo ou reiniciando descarta os pacotes em silêncio: sem resposta na
    conexão dentro de `timeout_conexao_s`, o pedido vira `503 motor_indisponivel` na hora.
    """

    def __init__(self, url: str, segredo: str, *, timeout_conexao_s: float, transporte: httpx.AsyncBaseTransport | None = None):
        self.url = url.rstrip("/")
        self.segredo = segredo
        self.timeout_conexao_s = timeout_conexao_s
        self.transporte = transporte

    async def enviar(self, caminho: str, *, prazo_s: float, **opcoes: Any) -> httpx.Response:
        tempos = httpx.Timeout(prazo_s, connect=self.timeout_conexao_s)
        cabecalhos = {**opcoes.pop("headers", {}), "Authorization": f"Bearer {self.segredo}"}
        try:
            async with httpx.AsyncClient(timeout=tempos, transport=self.transporte) as cliente:
                return await asyncio.wait_for(
                    cliente.post(f"{self.url}{caminho}", headers=cabecalhos, **opcoes), timeout=prazo_s
                )
        except (httpx.ConnectTimeout, httpx.ConnectError):
            raise ErroGateway(503, "motor_indisponivel", {"Retry-After": RETRY_AFTER_S}) from None
        except (TimeoutError, httpx.TimeoutException):
            raise ErroGateway(504, "prazo_esgotado") from None
        except httpx.HTTPError:
            raise ErroGateway(503, "motor_indisponivel", {"Retry-After": RETRY_AFTER_S}) from None
