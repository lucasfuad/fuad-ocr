"""Linhas `LinhaOcr` na resposta de `POST /v1/ocr`, lado do gateway.

O worker manda `ini` e `fim` em code points sobre o markdown da página; aqui eles
viram unidades de código UTF-16, as do `String.slice` do JavaScript.
Cada linha é conferida contra as invariantes do `linhaValida` do app cliente, e só os
campos `ini`, `fim`, `caixa` e `confianca` seguem adiante.
"""

from __future__ import annotations

import math
from typing import Any

CAMPOS = ("ini", "fim", "caixa", "confianca")


def deslocamentos_utf16(texto: str) -> list[int]:
    """Para cada índice de code point (0 a `len(texto)`), a posição em unidades UTF-16."""
    posicoes = [0] * (len(texto) + 1)
    acumulado = 0
    for indice, caractere in enumerate(texto):
        posicoes[indice] = acumulado
        acumulado += 2 if ord(caractere) > 0xFFFF else 1
    posicoes[len(texto)] = acumulado
    return posicoes


def _inteiro(valor: Any) -> bool:
    return isinstance(valor, int) and not isinstance(valor, bool)


def _fracao(valor: Any) -> bool:
    return isinstance(valor, (int, float)) and not isinstance(valor, bool) and math.isfinite(valor) and 0 <= valor <= 1


def _caixa_valida(bruta: Any) -> list[float] | None:
    if not isinstance(bruta, (list, tuple)) or len(bruta) != 4 or not all(_fracao(v) for v in bruta):
        return None
    x, y, w, h = (float(v) for v in bruta)
    if x + w > 1 or y + h > 1:
        return None
    return [x, y, w, h]


def linhas_da_pagina(texto: str, bruto: Any) -> list[dict[str, Any]]:
    """Converte e valida as linhas do worker; o que não serve é descartado sem derrubar a página.

    Linha com `ini`/`fim` fora de `0 ≤ ini < fim ≤ len(texto)`, sobreposta à anterior
    ou com confiança fora de [0, 1] sai da lista; caixa inválida vira `None`.
    """
    if not isinstance(bruto, list):
        return []
    posicoes: list[int] | None = None
    linhas: list[dict[str, Any]] = []
    fim_anterior = 0
    for item in bruto:
        if not isinstance(item, dict):
            continue
        ini, fim, confianca = item.get("ini"), item.get("fim"), item.get("confianca")
        if not (_inteiro(ini) and _inteiro(fim) and 0 <= ini < fim <= len(texto)) or not _fracao(confianca):
            continue
        if posicoes is None:
            posicoes = deslocamentos_utf16(texto)
        ini16, fim16 = posicoes[ini], posicoes[fim]
        if ini16 < fim_anterior:
            continue
        linhas.append({"ini": ini16, "fim": fim16, "caixa": _caixa_valida(item.get("caixa")), "confianca": float(confianca)})
        fim_anterior = fim16
    return linhas
