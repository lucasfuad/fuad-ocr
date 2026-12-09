"""Apoio dos testes da Páginas sintéticas desenhadas com gabarito e oráculos do app cliente.

Nenhuma página é real. Cada página sintética é uma lista de linhas de markdown
com a posição em que a linha "foi desenhada" numa imagem de 1000 × 1400 px. Daí
saem o gabarito (a caixa certa de cada linha), os polígonos que um detector
devolveria (com um pequeno ruído, linhas que faltam e linhas partidas) e os
tokens que o vLLM devolveria (bytes UTF-8 em pedaços de 3, com logprob por
linha). Os imports de `fuad_ocr` ficam dentro das funções, para o RED de cada
caso apontar o comportamento ausente.
"""

from __future__ import annotations

import math
import random
from dataclasses import dataclass, field
from typing import Any

LARGURA = 1000
ALTURA = 1400
ALTURA_LINHA = 28
LARGURA_CARACTERE = 14  # metade da altura da linha: densidade 0,5

Caixa = tuple[float, float, float, float]


@dataclass
class LinhaDesenhada:
    """Uma linha física do markdown e onde ela aparece na imagem sintética.

    `conteudo` é o recorte esperado (`texto.slice(ini, fim)`), sem a marcação de
    bloco. `x`/`y` em pixels; `None` quando a linha não é desenhada (separador de
    tabela, linha em branco). `caixas_px` substitui a caixa única (células de
    tabela). `detectada=False` some do detector; `partida=True` vira duas caixas.
    """

    markdown: str
    conteudo: str | None = None
    x: int | None = None
    y: int | None = None
    confianca: float = 0.95
    detectada: bool = True
    partida: bool = False
    caixas_px: list[tuple[int, int, int, int]] | None = None


@dataclass
class PaginaSintetica:
    texto: str
    conteudos: list[str]
    gabarito: list[Caixa | None]
    poligonos: list[list[tuple[int, int]]]
    tokens: list[Any]
    largura: int = LARGURA
    altura: int = ALTURA
    confiancas: list[float] = field(default_factory=list)


def _visivel(conteudo: str) -> int:
    return sum(1 for c in conteudo if c not in "*_`~")


def _retangulo(x0: float, y0: float, x1: float, y1: float) -> list[tuple[int, int]]:
    return [(round(x0), round(y0)), (round(x1), round(y0)), (round(x1), round(y1)), (round(x0), round(y1))]


def _normalizada(x0: float, y0: float, x1: float, y1: float) -> Caixa:
    return (x0 / LARGURA, y0 / ALTURA, (x1 - x0) / LARGURA, (y1 - y0) / ALTURA)


def pagina_sintetica(
    linhas: list[LinhaDesenhada], *, semente: int = 7, ruido_px: int = 2, embaralhar: bool = True
) -> PaginaSintetica:
    """Monta texto, gabarito, polígonos do detector e tokens de uma página sintética."""
    from fuad_ocr.alinhamento import Token

    sorteio = random.Random(semente)
    texto = "\n".join(linha.markdown for linha in linhas)
    conteudos: list[str] = []
    gabarito: list[Caixa | None] = []
    confiancas: list[float] = []
    poligonos: list[list[tuple[int, int]]] = []

    def ruido() -> int:
        return sorteio.randint(-ruido_px, ruido_px)

    for linha in linhas:
        if linha.conteudo is None:
            continue
        conteudos.append(linha.conteudo)
        confiancas.append(linha.confianca)
        if linha.caixas_px is not None:
            x0 = min(c[0] for c in linha.caixas_px)
            y0 = min(c[1] for c in linha.caixas_px)
            x1 = max(c[2] for c in linha.caixas_px)
            y1 = max(c[3] for c in linha.caixas_px)
            gabarito.append(_normalizada(x0, y0, x1, y1))
            if linha.detectada:
                poligonos.extend(_retangulo(a + ruido(), b + ruido(), c + ruido(), d + ruido()) for a, b, c, d in linha.caixas_px)
            continue
        if linha.x is None or linha.y is None:
            gabarito.append(None)
            continue
        x0, y0 = linha.x, linha.y
        x1, y1 = x0 + _visivel(linha.conteudo) * LARGURA_CARACTERE, y0 + ALTURA_LINHA
        gabarito.append(_normalizada(x0, y0, x1, y1))
        if not linha.detectada:
            continue
        if linha.partida:
            meio = (x0 + x1) // 2
            poligonos.append(_retangulo(x0 + ruido(), y0 + ruido(), meio - 5, y1 + ruido()))
            poligonos.append(_retangulo(meio + 5, y0 + ruido(), x1 + ruido(), y1 + ruido()))
        else:
            poligonos.append(_retangulo(x0 + ruido(), y0 + ruido(), x1 + ruido(), y1 + ruido()))
    if embaralhar:
        sorteio.shuffle(poligonos)

    # Tokens: pedaços de 3 bytes do UTF-8 (cortam caracteres multibyte de propósito),
    # com o logprob da linha física onde o pedaço começa.
    brutos = texto.encode("utf-8")
    linha_do_byte: list[int] = []
    for indice, linha in enumerate(linhas):
        linha_do_byte.extend([indice] * (len(linha.markdown.encode("utf-8")) + 1))
    tokens = []
    for inicio in range(0, len(brutos), 3):
        confianca = linhas[linha_do_byte[inicio]].confianca
        tokens.append(Token(brutos[inicio : inicio + 3], math.log(confianca)))
    return PaginaSintetica(texto, conteudos, gabarito, poligonos, tokens, confiancas=confiancas)


async def linhas_do_worker(
    pagina: PaginaSintetica,
    *,
    detectar=None,
    gerar=None,
    config=None,
):
    """O que o worker da faria: `ler_pagina_com_linhas` com geração e detector sintéticos."""
    from fuad_ocr.alinhamento import ConfigDetector, ler_pagina_com_linhas

    async def gerar_padrao():
        return pagina.texto, pagina.tokens

    async def detectar_padrao():
        return pagina.poligonos

    return await ler_pagina_com_linhas(
        gerar or gerar_padrao,
        detectar or detectar_padrao,
        largura=pagina.largura,
        altura=pagina.altura,
        config=config or ConfigDetector(),
    )


def corpo_do_worker(resultado) -> dict[str, Any]:
    """Comportamento do `WorkerFalso` que devolve o texto e as linhas do worker."""
    return {"texto": resultado.texto, "linhas": resultado.linhas}


def fatia_js(texto: str, ini: int, fim: int) -> str:
    """`texto.slice(ini, fim)` do JavaScript: recorte em unidades UTF-16.

    A decodificação estrita falha se o recorte partir um par substituto.
    """
    return texto.encode("utf-16-le")[2 * ini : 2 * fim].decode("utf-16-le")


def comprimento_js(texto: str) -> int:
    return len(texto.encode("utf-16-le")) // 2


def _numero(valor: Any) -> bool:
    return isinstance(valor, (int, float)) and not isinstance(valor, bool) and math.isfinite(valor)


def linha_valida_do_cliente(linha: dict[str, Any]) -> bool:
    """Invariantes do `linhaValida` do app cliente."""
    ini, fim, caixa, confianca = linha.get("ini"), linha.get("fim"), linha.get("caixa"), linha.get("confianca")
    if not (isinstance(ini, int) and isinstance(fim, int)) or isinstance(ini, bool) or isinstance(fim, bool):
        return False
    if not 0 <= ini <= fim:
        return False
    if not isinstance(caixa, list) or len(caixa) != 4 or not all(_numero(v) and 0 <= v <= 1 for v in caixa):
        return False
    x, y, w, h = caixa
    if x + w > 1 or y + h > 1:
        return False
    return _numero(confianca) and 0 <= confianca <= 1


def iou(a, b) -> float:
    ax0, ay0, aw, ah = a
    bx0, by0, bw, bh = b
    largura = max(0.0, min(ax0 + aw, bx0 + bw) - max(ax0, bx0))
    altura = max(0.0, min(ay0 + ah, by0 + bh) - max(ay0, by0))
    intersecao = largura * altura
    uniao = aw * ah + bw * bh - intersecao
    return intersecao / uniao if uniao > 0 else 0.0


PALAVRAS = (
    "processo juiz parte autos prazo recurso decisão sentença audiência réu autor advogado "
    "certidão petição despacho intimação citação perícia laudo testemunha cartório comarca "
    "vara tribunal acórdão relator embargos apelação mandado penhora execução custas"
).split()


def _frase(sorteio: random.Random, caracteres: int) -> str:
    palavras: list[str] = []
    while len(" ".join(palavras)) < caracteres:
        palavras.append(sorteio.choice(PALAVRAS))
    return " ".join(palavras)[:caracteres].rstrip() or "texto"


def amostra_sintetica(
    semente: int = 2026, paginas: int = 20, *, faltando: float = 0.1, partidas: float = 0.1, ruido_px: int = 2
) -> list[PaginaSintetica]:
    """Amostra de ensaio com gabarito: uma ou duas colunas, título, linhas que faltam no
    detector e linhas partidas (10% cada, por padrão). Mesma amostra que o ensaio lê no worker real."""
    sorteio = random.Random(semente)
    amostra = []
    for numero in range(paginas):
        duas_colunas = numero % 3 == 2
        linhas = [LinhaDesenhada("# " + (titulo := _frase(sorteio, sorteio.randint(15, 40))), titulo, 80, 40)]
        colunas = [(80, 26), (540, 26)] if duas_colunas else [(80, 60)]
        for x, maximo in colunas:
            y = 100
            for _ in range(sorteio.randint(8, 14)):
                conteudo = _frase(sorteio, sorteio.randint(8, maximo))
                marcador = sorteio.choice(["", "", "", "- "])
                sorteado = sorteio.random()
                linhas.append(
                    LinhaDesenhada(
                        marcador + conteudo,
                        conteudo,
                        x,
                        y,
                        confianca=sorteio.uniform(0.6, 0.99),
                        detectada=sorteado >= faltando,
                        partida=faltando <= sorteado < faltando + partidas and len(conteudo) >= 12,
                    )
                )
                y += 44
        amostra.append(pagina_sintetica(linhas, semente=semente + numero, ruido_px=ruido_px))
    return amostra
