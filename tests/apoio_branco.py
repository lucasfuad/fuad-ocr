"""Apoio dos testes da página em branco: páginas sintéticas desenhadas.

Todas são geradas aqui, com o Pillow, no tamanho de uma página do app cliente; nenhuma é
página real. A quase branca imita o escaneamento: fundo levemente cinza, ruído
gaussiano e pontos de poeira.
"""

from __future__ import annotations

import array
import io
import random

from PIL import Image, ImageDraw, ImageFont

LARGURA, ALTURA = 1240, 1754
PARAGRAFO = (
    "Certifico que o processo foi recebido nesta data.",
    "As partes foram intimadas para se manifestar no prazo.",
    "Nada mais havendo, encerro o presente termo.",
)


def _bytes(imagem: Image.Image, formato: str = "PNG") -> bytes:
    saida = io.BytesIO()
    imagem.save(saida, format=formato, **({"quality": 85} if formato == "JPEG" else {}))
    return saida.getvalue()


def _texto(imagem: Image.Image, linhas, *, cor: int = 0, tamanho: int = 40, topo: int = 160) -> Image.Image:
    desenho = ImageDraw.Draw(imagem)
    fonte = ImageFont.load_default(size=tamanho)
    for indice, linha in enumerate(linhas):
        desenho.text((120, topo + indice * int(tamanho * 1.8)), linha, fill=cor, font=fonte)
    return imagem


def branca(formato: str = "PNG") -> bytes:
    return _bytes(Image.new("L", (LARGURA, ALTURA), 255), formato)


def quase_branca(formato: str = "PNG", semente: int = 7) -> bytes:
    """Fundo 242 com ruído gaussiano (sigma 6), 300 pontos isolados escuros e 12 grãos de poeira 2 × 2."""
    sorteio = random.Random(semente)
    ruido = Image.effect_noise((LARGURA, ALTURA), 6).point(lambda v: min(255, max(0, v + 114)))
    desenho = ImageDraw.Draw(ruido)
    for _ in range(300):
        desenho.point((sorteio.randrange(LARGURA), sorteio.randrange(ALTURA)), fill=sorteio.randrange(0, 90))
    for _ in range(12):
        x, y = sorteio.randrange(LARGURA - 2), sorteio.randrange(ALTURA - 2)
        desenho.rectangle((x, y, x + 1, y + 1), fill=120)
    return _bytes(ruido.convert("RGB"), formato)


def uma_linha_curta() -> bytes:
    return _bytes(_texto(Image.new("L", (LARGURA, ALTURA), 255), ["Assinado em 04/11/2026."]))


def paragrafo() -> bytes:
    return _bytes(_texto(Image.new("RGB", (LARGURA, ALTURA), "white"), PARAGRAFO))


def texto_claro_em_fundo_escuro() -> bytes:
    return _bytes(_texto(Image.new("L", (LARGURA, ALTURA), 30), PARAGRAFO, cor=235))


def paragrafo_cinza(tom: int = 200) -> bytes:
    """Parágrafo de baixo contraste (escaneamento desbotado ou texto cinza claro)."""
    return _bytes(_texto(Image.new("L", (LARGURA, ALTURA), 255), PARAGRAFO, cor=tom))


def paragrafo_em_fundo_transparente() -> bytes:
    """Texto preto opaco sobre um fundo preto totalmente transparente (PNG RGBA)."""
    imagem = Image.new("RGBA", (LARGURA, ALTURA), (0, 0, 0, 0))
    ImageDraw.Draw(imagem).multiline_text(
        (120, 160), "\n".join(PARAGRAFO), fill=(0, 0, 0, 255), font=ImageFont.load_default(size=40), spacing=30
    )
    return _bytes(imagem)


def branca_com_transparencia() -> bytes:
    """Página branca com canal alfa todo opaco (RGBA), sem texto."""
    return _bytes(Image.new("RGBA", (LARGURA, ALTURA), (255, 255, 255, 255)))


def toda_transparente() -> bytes:
    """PNG RGBA sem nenhum pixel opaco."""
    return _bytes(Image.new("RGBA", (LARGURA, ALTURA), (255, 255, 255, 0)))


def paragrafo_16_bits() -> bytes:
    """Parágrafo cinza escuro (cerca de 10000 de 65535) num PNG em tons de cinza de 16 bits."""
    oito = _texto(Image.new("L", (LARGURA, ALTURA), 255), PARAGRAFO, cor=39)
    dezesseis = array.array("H", (valor * 257 for valor in oito.tobytes()))
    return _bytes(Image.frombytes("I;16", oito.size, dezesseis.tobytes()))
