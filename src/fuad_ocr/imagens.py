"""Dimensões de JPEG, PNG e WebP lidas só do cabeçalho, sem decodificar a imagem.

O gateway não abre a imagem: lê largura e altura para aplicar o limite de
pixels antes de mandar a página ao worker. Cabeçalho que não abre como o tipo
declarado é `imagem_invalida`.
"""

from __future__ import annotations

TIPOS_ACEITOS = ("image/jpeg", "image/png", "image/webp")
_ASSINATURA_PNG = b"\x89PNG\r\n\x1a\n"
# Marcadores SOF do JPEG (exceto DHT C4, JPG C8 e DAC CC), que trazem a altura e a largura.
_MARCADORES_SOF = {0xC0, 0xC1, 0xC2, 0xC3, 0xC5, 0xC6, 0xC7, 0xC9, 0xCA, 0xCB, 0xCD, 0xCE, 0xCF}


def _jpeg(dados: bytes) -> tuple[int, int] | None:
    if not dados.startswith(b"\xff\xd8"):
        return None
    i = 2
    while i + 4 <= len(dados):
        if dados[i] != 0xFF:
            return None
        marcador = dados[i + 1]
        if marcador == 0xFF:
            i += 1
            continue
        if marcador == 0x01 or 0xD0 <= marcador <= 0xD8:
            i += 2
            continue
        if marcador in (0xD9, 0xDA):
            return None
        comprimento = int.from_bytes(dados[i + 2 : i + 4], "big")
        if comprimento < 2:
            return None
        if marcador in _MARCADORES_SOF:
            if comprimento < 7 or i + 9 > len(dados):
                return None
            altura = int.from_bytes(dados[i + 5 : i + 7], "big")
            largura = int.from_bytes(dados[i + 7 : i + 9], "big")
            return (largura, altura) if largura and altura else None
        i += 2 + comprimento
    return None


def _png(dados: bytes) -> tuple[int, int] | None:
    if len(dados) < 24 or not dados.startswith(_ASSINATURA_PNG) or dados[12:16] != b"IHDR":
        return None
    largura = int.from_bytes(dados[16:20], "big")
    altura = int.from_bytes(dados[20:24], "big")
    return (largura, altura) if largura and altura else None


def _webp(dados: bytes) -> tuple[int, int] | None:
    if len(dados) < 30 or dados[:4] != b"RIFF" or dados[8:12] != b"WEBP":
        return None
    pedaco = dados[12:16]
    if pedaco == b"VP8X":
        return 1 + int.from_bytes(dados[24:27], "little"), 1 + int.from_bytes(dados[27:30], "little")
    if pedaco == b"VP8L":
        if dados[20] != 0x2F:
            return None
        bits = int.from_bytes(dados[21:25], "little")
        return (bits & 0x3FFF) + 1, ((bits >> 14) & 0x3FFF) + 1
    if pedaco == b"VP8 ":
        if dados[23:26] != b"\x9d\x01\x2a":
            return None
        largura = int.from_bytes(dados[26:28], "little") & 0x3FFF
        altura = int.from_bytes(dados[28:30], "little") & 0x3FFF
        return (largura, altura) if largura and altura else None
    return None


_LEITORES = {"image/jpeg": _jpeg, "image/png": _png, "image/webp": _webp}


def dimensoes(tipo: str, dados: bytes) -> tuple[int, int] | None:
    """(largura, altura) pelo cabeçalho do tipo declarado; `None` se não abrir como ele."""
    leitor = _LEITORES.get(tipo)
    return leitor(dados) if leitor else None


def verificar_imagem(tipo: str, dados: bytes, *, max_pixels: int, max_lado: int) -> str | None:
    """Causa do erro da página (`imagem_invalida` ou `imagem_grande_demais`) ou `None`."""
    medidas = dimensoes(tipo, dados)
    if medidas is None:
        return "imagem_invalida"
    largura, altura = medidas
    if largura > max_lado or altura > max_lado or largura * altura > max_pixels:
        return "imagem_grande_demais"
    return None
