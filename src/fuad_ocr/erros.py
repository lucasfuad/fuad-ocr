"""Erros do gateway e o envelope comum `{"erro", "mensagem", "correlacao"}`."""

from __future__ import annotations

import uuid

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

MENSAGENS = {
    "token_ausente": "Pedido sem token de acesso.",
    "token_invalido": "Token de acesso inválido.",
    "conta_nao_ativa": "A conta não está ativa.",
    "licenca_sem_ocr": "A licença não inclui o OCR.",
    "validacao_indisponivel": "Não foi possível validar o acesso agora.",
    "motor_indisponivel": "O motor de OCR está indisponível.",
    "prazo_esgotado": "O pedido passou do prazo.",
    "rota_inexistente": "Rota inexistente.",
    "pedido_invalido": "Pedido inválido.",
    "limite_paginas": "O pedido passou do limite de páginas.",
    "limite_tamanho": "O pedido passou do limite de bytes.",
    "tipo_nao_suportado": "Tipo de corpo não suportado; use multipart/form-data.",
    "capacidade_esgotada": "A GPU está sem vagas agora.",
    "pdf_invalido": "O PDF não abre.",
    "pdf_protegido": "O PDF é protegido por senha.",
    # Canal gateway → worker: respostas do adaptador do worker.
    "origem_recusada": "Origem não autorizada no canal do worker.",
    "segredo_invalido": "Segredo do canal inválido.",
    "imagem_invalida": "A imagem da página não abre.",
    "falha_do_motor": "O motor de OCR falhou nesta página.",
    "erro_interno": "Erro interno.",
}


class ErroGateway(Exception):
    """Erro com status HTTP e código estável; nunca carrega conteúdo do pedido.

    `detalhe` é uma causa vinda de uma tabela fixa do gateway (a do PDFium, por exemplo), nunca o texto de uma exceção nem bytes do pedido.
    """

    def __init__(
        self,
        status: int,
        codigo: str,
        cabecalhos: dict[str, str] | None = None,
        extras: dict[str, str | int] | None = None,
        detalhe: str | None = None,
    ):
        super().__init__(codigo)
        self.status = status
        self.codigo = codigo
        self.cabecalhos = cabecalhos or {}
        self.extras = extras or {}
        self.detalhe = detalhe


def correlacao_do(pedido: Request) -> str:
    atual = getattr(pedido.state, "correlacao", None)
    if not atual:
        atual = uuid.uuid4().hex
        pedido.state.correlacao = atual
    return atual


def envelope(
    pedido: Request,
    status: int,
    codigo: str,
    cabecalhos: dict[str, str] | None = None,
    extras: dict[str, str | int] | None = None,
    detalhe: str | None = None,
) -> JSONResponse:
    """Envelope comum; os extras (`campo`, `limite`) nunca sobrescrevem os três campos fixos."""
    mensagem = MENSAGENS.get(codigo, MENSAGENS["erro_interno"])
    if detalhe:
        mensagem = f"{mensagem} Causa do PDFium: {detalhe}."
    corpo = {**(extras or {})}
    corpo.update({"erro": codigo, "mensagem": mensagem, "correlacao": correlacao_do(pedido)})
    return JSONResponse(corpo, status_code=status, headers=cabecalhos)


def instalar_tratadores(app: FastAPI) -> None:
    """Erros conhecidos, 404 e validação saem no envelope comum; o 500 fica com `RegistroDeAcesso`."""

    @app.exception_handler(ErroGateway)
    async def _erro_gateway(pedido: Request, erro: ErroGateway):
        return envelope(pedido, erro.status, erro.codigo, erro.cabecalhos, erro.extras, erro.detalhe)

    @app.exception_handler(StarletteHTTPException)
    async def _http(pedido: Request, erro: StarletteHTTPException):
        if erro.status_code in (404, 405):
            return envelope(pedido, 404, "rota_inexistente")
        return envelope(pedido, erro.status_code, "pedido_invalido")

    @app.exception_handler(RequestValidationError)
    async def _validacao(pedido: Request, erro: RequestValidationError):
        return envelope(pedido, 400, "pedido_invalido")
