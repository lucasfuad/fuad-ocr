"""Régua de texto útil do app cliente e montagem da resposta v1 de `POST /v1/ocr`."""

from __future__ import annotations

import unicodedata
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

CONTRATO = "v1"
TAMANHO_REVISAO = 32
MINIMO_DE_LETRAS = 100
MAXIMO_DE_CONTROLES = 0.01
# página curta com texto real. Abaixo de 100 letras, a página só é `ok` se o
# detector achou o texto: pelo menos uma linha com caixa e metade das letras nelas.
MINIMO_DE_LETRAS_CURTA = 30
FRACAO_ANCORADA = 0.5

Estado = Literal["ok", "sem_texto_util", "erro"]


def _controle(caractere: str) -> bool:
    """Mesma classe do app cliente: `[\\x00-\\x08\\x0e-\\x1f\\ufffd]` (tab, quebra e retorno ficam de fora)."""
    codigo = ord(caractere)
    return codigo <= 0x08 or 0x0E <= codigo <= 0x1F or codigo == 0xFFFD


def contar_letras(texto: str) -> int:
    """Letras (`\\p{L}`) do texto, a mesma contagem da régua do app cliente."""
    return sum(1 for c in texto if unicodedata.category(c).startswith("L"))


def _poucos_controles(texto: str) -> bool:
    """Menos de 1% de controles sobre o comprimento em unidades UTF-16, como o `length` do JavaScript."""
    controles = sum(1 for c in texto if _controle(c))
    comprimento = len(texto.encode("utf-16-le")) // 2
    return controles / max(1, comprimento) < MAXIMO_DE_CONTROLES


def texto_util(texto: str) -> bool:
    """Régua do `textoNativoUtil` do app cliente: 100 letras ou mais e menos de 1% de controles."""
    return contar_letras(texto) >= MINIMO_DE_LETRAS and _poucos_controles(texto)


def letras_ancoradas(texto: str, linhas: Sequence[dict[str, Any]]) -> int:
    """Letras do texto dentro das linhas com caixa."""
    trechos = sorted((linha["ini"], linha["fim"]) for linha in linhas if linha.get("caixa") is not None)
    if not trechos:
        return 0
    total, posicao, indice = 0, 0, 0
    for caractere in texto:
        while indice < len(trechos) and trechos[indice][1] <= posicao:
            indice += 1
        if indice == len(trechos):
            break
        if trechos[indice][0] <= posicao and unicodedata.category(caractere).startswith("L"):
            total += 1
        posicao += 2 if ord(caractere) > 0xFFFF else 1
    return total


def texto_curto_ancorado(texto: str, linhas: Sequence[dict[str, Any]]) -> bool:
    """abaixo de 100 letras, `ok` com o mínimo da página curta e o texto ancorado no detector.

    A alucinação de página em branco não tem linha com caixa e continua barrada.
    """
    letras = contar_letras(texto)
    if letras < MINIMO_DE_LETRAS_CURTA or not _poucos_controles(texto):
        return False
    return letras_ancoradas(texto, linhas) >= FRACAO_ANCORADA * letras


@dataclass(frozen=True)
class PaginaLida:
    numero: int
    estado: Estado
    tempo_ms: int
    texto: str = ""
    causa: str | None = None
    linhas: tuple[dict[str, Any], ...] = ()  # `{ini, fim, caixa, confianca}` em UTF-16, só em `ok`

    def como_json(self) -> dict[str, Any]:
        if self.estado == "erro":
            return {"numero": self.numero, "estado": "erro", "causa": self.causa, "linhas": [], "tempo_ms": self.tempo_ms}
        linhas = [dict(linha) for linha in self.linhas] if self.estado == "ok" else []
        return {"numero": self.numero, "estado": self.estado, "texto": self.texto, "linhas": linhas, "tempo_ms": self.tempo_ms}


def pagina_do_texto(numero: int, texto: str, tempo_ms: int, linhas: Sequence[dict[str, Any]] = ()) -> PaginaLida:
    """Página `ok` com as linhas; `sem_texto_util` sai sem texto e sem linhas."""
    if texto_util(texto) or texto_curto_ancorado(texto, linhas):
        return PaginaLida(numero, "ok", tempo_ms, texto=texto, linhas=tuple(linhas))
    return PaginaLida(numero, "sem_texto_util", tempo_ms)


def pagina_com_erro(numero: int, causa: str, tempo_ms: int) -> PaginaLida:
    return PaginaLida(numero, "erro", tempo_ms, causa=causa)


def revisao_dos_pesos(pesos_sha256: str) -> str:
    return pesos_sha256[:TAMANHO_REVISAO]


def totais(paginas: list[PaginaLida]) -> dict[str, int]:
    return dict(Counter(p.estado for p in paginas))


def montar_resposta(paginas: list[PaginaLida], modelo: tuple[str | None, str | None], tempo_ms: int) -> dict[str, Any]:
    nome, revisao = modelo
    return {
        "contrato": CONTRATO,
        "modelo": {"nome": nome, "revisao": revisao},
        "paginas": [p.como_json() for p in paginas],
        "tempo_ms": tempo_ms,
    }
