"""As duas aplicações do gateway: a interna (rede de serviços) e a pública (clientes desktop).

O rótulo do consumidor do app cliente é fixado na construção de cada aplicação:
interna = `app-web`, pública = `app-desktop`. Nenhum cabeçalho do
pedido muda esse rótulo.
"""

from __future__ import annotations

import asyncio
from collections.abc import Awaitable, Callable
from dataclasses import dataclass

import httpx
from fastapi import Depends, FastAPI, Request
from fastapi.responses import Response

from fuad_ocr.autenticacao import (
    Identidade,
    autenticar_consumidor,
    eh_token_de_consumidor,
    extrair_bearer,
    identidade_da_pessoa,
)
from fuad_ocr.configuracao import Configuracao
from fuad_ocr.erros import ErroGateway, instalar_tratadores
from fuad_ocr.painel import ValidadorDoPainel
from fuad_ocr.registro import RegistroDeAcesso

TratadorOcr = Callable[[Request, Identidade], Awaitable[Response]]
RETRY_AFTER_S = "30"


async def motor_indisponivel(pedido: Request, identidade: Identidade) -> Response:
    """Ponto de extensão do `POST /v1/ocr`; o tratamento do corpo fica em `ocr.py`."""
    raise ErroGateway(503, "motor_indisponivel", {"Retry-After": RETRY_AFTER_S})


@dataclass(frozen=True)
class Aplicacoes:
    interna: FastAPI
    publica: FastAPI


def criar_aplicacoes(
    config: Configuracao,
    *,
    cliente_painel: httpx.AsyncClient | None = None,
    tratador_ocr: TratadorOcr = motor_indisponivel,
    validador: ValidadorDoPainel | None = None,
) -> Aplicacoes:
    validador = validador or ValidadorDoPainel(config, cliente_painel or httpx.AsyncClient(timeout=10))

    def identidade_para(rotulo: str, aceita_servico: bool):
        async def identidade_do_pedido(pedido: Request) -> Identidade:
            token = extrair_bearer(pedido.headers.get("authorization"))
            if eh_token_de_consumidor(token):
                if not aceita_servico:
                    raise ErroGateway(401, "token_invalido")
                identidade = autenticar_consumidor(token, config.consumidores)
            else:
                licenca = await validador.validar(token)
                identidade = identidade_da_pessoa(rotulo, licenca.conta_id)
            pedido.state.consumidor = identidade.consumidor
            return identidade

        return identidade_do_pedido

    def com_prazo(prazo_s: float, identidade_do_pedido):
        """O prazo conta desde a entrada do pedido, incluindo a validação no Painel.

        O tratador do OCR recebe o limite em `pedido.state` e responde por página
        antes dele; o 504 fica como proteção.
        """

        async def ocr(pedido: Request) -> Response:
            pedido.state.prazo_s = prazo_s
            pedido.state.limite = asyncio.get_running_loop().time() + prazo_s

            async def fluxo() -> Response:
                return await tratador_ocr(pedido, await identidade_do_pedido(pedido))

            try:
                return await asyncio.wait_for(fluxo(), timeout=prazo_s)
            except TimeoutError:
                raise ErroGateway(504, "prazo_esgotado") from None

        return ocr

    def nova(titulo: str) -> FastAPI:
        app = FastAPI(title=titulo, docs_url=None, redoc_url=None, openapi_url=None)
        instalar_tratadores(app)
        app.add_middleware(RegistroDeAcesso)
        return app

    interna = nova("fuad-ocr interno")
    da_interna = identidade_para("app-web", aceita_servico=True)
    ocr_interno = com_prazo(config.prazo_interno_s, da_interna)

    @interna.get("/v1/eu")
    async def eu(identidade: Identidade = Depends(da_interna)):
        corpo = {"id": identidade.consumidor, "nome": identidade.nome}
        if identidade.escritorio is not None:
            corpo["escritorio"] = identidade.escritorio
        return corpo

    @interna.post("/v1/ocr")
    async def ocr_da_interna(pedido: Request):
        return await ocr_interno(pedido)

    publica = nova("fuad-ocr público")
    da_publica = identidade_para("app-desktop", aceita_servico=False)
    ocr_publico = com_prazo(config.prazo_publico_s, da_publica)

    @publica.post("/v1/ocr")
    async def ocr_da_publica(pedido: Request):
        return await ocr_publico(pedido)

    return Aplicacoes(interna=interna, publica=publica)
