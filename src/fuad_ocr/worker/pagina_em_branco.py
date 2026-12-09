"""Página em branco antes do modelo: não gasta GPU com folha sem tinta.

O LightOnOCR alucina um modelo de documento numa página em branco (observado em
04/11/2026), e o texto inventado passa na régua das 100
letras. Aqui a página é reduzida por média de área até no máximo `LADO_DA_REDUCAO`
pixels no maior lado, o que dilui o ruído de escaneamento, e conta-se a tinta: pixels
que se afastam do fundo (a mediana) em pelo menos `CONTRASTE` níveis, para cima ou
para baixo, e que têm pelo menos um vizinho também de tinta, o que descarta pontos
isolados de poeira. Abaixo de `MINIMO_DE_TINTA` a página é branca.

O erro perigoso é tomar por branca uma página com texto, então a régua é conservadora:
o contraste mínimo é baixo (texto cinza claro ou desbotado ainda conta), e uma página
com 100 letras, o mínimo para ficar `ok`, deixa milhares de pixels de tinta nessa
escala. Imagem que não decodifica, que tem algum pixel transparente (alfa abaixo de
255 ou cor transparente) ou que não é de 8 bits por canal (por exemplo, cinza de 16
bits) vai ao modelo, como antes; alfa todo opaco não muda nada.
"""

from __future__ import annotations

import io
import math
import warnings

LADO_DA_REDUCAO = 1000
CONTRASTE = 12
MINIMO_DE_TINTA = 200
_VIZINHOS = (1, 1, 1, 1, 0, 1, 1, 1, 1)
_COM_ALFA = frozenset({"RGBA", "RGBa", "LA", "La", "PA"})
_MODOS_DE_8_BITS = frozenset({"1", "L", "P", "RGB", "RGBX", "CMYK", "YCbCr", "LAB", "HSV"}) | _COM_ALFA


def em_branco(dados: bytes) -> bool:
    try:
        from PIL import Image, ImageChops, ImageFilter

        with warnings.catch_warnings():
            warnings.simplefilter("error", Image.DecompressionBombWarning)
            imagem = Image.open(io.BytesIO(dados))
            if imagem.mode not in _MODOS_DE_8_BITS or _tem_transparencia(imagem):
                # Fora dos modos de 8 bits (16 bits, inteiro, ponto flutuante), `convert("L")`
                # corta os valores em vez de escalá-los; essas imagens também vão ao modelo.
                # Sem saber sobre que fundo o modelo vê a transparência, a página vai a ele.
                return False
            fator = max(1, math.ceil(max(imagem.size) / LADO_DA_REDUCAO))
            if imagem.format == "JPEG":
                imagem.draft("L", (imagem.width // fator, imagem.height // fator))
            cinza = imagem.convert("L")
        fator = max(1, math.ceil(max(cinza.size) / LADO_DA_REDUCAO))
        reduzida = cinza.reduce(fator) if fator > 1 else cinza
    except Exception:  # noqa: BLE001 — sem decodificar, a página segue para o modelo
        return False
    histograma = reduzida.histogram()
    total, acumulado, fundo = sum(histograma), 0, 255
    for valor, quantos in enumerate(histograma):
        acumulado += quantos
        if acumulado * 2 >= total:
            fundo = valor
            break
    tinta = reduzida.point(lambda v: 255 if abs(v - fundo) >= CONTRASTE else 0)
    # Só conta o pixel de tinta que tem ao menos um vizinho de tinta (soma dos 8 vizinhos > 0).
    vizinhanca = tinta.filter(ImageFilter.Kernel((3, 3), _VIZINHOS, scale=1))
    com_vizinho = ImageChops.multiply(tinta, vizinhanca)
    return com_vizinho.histogram()[255] < MINIMO_DE_TINTA


def _tem_transparencia(imagem) -> bool:
    if "transparency" in imagem.info:
        return True
    if imagem.mode not in _COM_ALFA:
        return False
    alfa = (imagem if imagem.mode != "PA" else imagem.convert("RGBA")).getchannel("A")
    return alfa.getextrema()[0] < 255
