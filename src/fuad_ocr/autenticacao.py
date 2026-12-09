"""Identidade do pedido: token de consumidor de serviço ou token da pessoa no Painel."""

from __future__ import annotations

import hmac
from dataclasses import dataclass
from typing import Literal

from fuad_ocr.configuracao import PREFIXO_TOKEN_CONSUMIDOR, ConsumidorDeServico
from fuad_ocr.erros import ErroGateway

NOMES_DO_APP = {"app-web": "App web", "app-desktop": "App desktop"}


@dataclass(frozen=True)
class Identidade:
    consumidor: str
    nome: str
    escritorio: str | None
    origem: Literal["servico", "pessoa"]


def extrair_bearer(cabecalho: str | None) -> str:
    """Token do cabeçalho `Authorization: Bearer <token>`; `401` sem ler mais nada do pedido."""
    if cabecalho is None or not cabecalho.strip():
        raise ErroGateway(401, "token_ausente")
    esquema, _, token = cabecalho.strip().partition(" ")
    if esquema.lower() != "bearer":
        raise ErroGateway(401, "token_invalido")
    token = token.strip()
    if not token:
        raise ErroGateway(401, "token_ausente")
    if " " in token:
        raise ErroGateway(401, "token_invalido")
    return token


def eh_token_de_consumidor(token: str) -> bool:
    return token.startswith(PREFIXO_TOKEN_CONSUMIDOR)


def autenticar_consumidor(token: str, consumidores: tuple[ConsumidorDeServico, ...]) -> Identidade:
    """Compara com todos os consumidores em tempo constante; `401 token_invalido` se nenhum bater."""
    encontrado = None
    apresentado = token.encode()
    for consumidor in consumidores:
        if hmac.compare_digest(apresentado, consumidor.token.encode()):
            encontrado = consumidor
    if encontrado is None:
        raise ErroGateway(401, "token_invalido")
    return Identidade(consumidor=encontrado.id, nome=encontrado.nome, escritorio=None, origem="servico")


def identidade_da_pessoa(rotulo: str, escritorio: str) -> Identidade:
    return Identidade(consumidor=rotulo, nome=NOMES_DO_APP[rotulo], escritorio=escritorio, origem="pessoa")
