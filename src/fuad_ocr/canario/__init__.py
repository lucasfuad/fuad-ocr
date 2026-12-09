"""Página sintética do canário e a conferência do texto lido.

A página e o texto esperado são conferidos pelo SHA-256 na subida: arquivo
ausente ou alterado impede o gateway de subir, em vez de reportar `ok` falso.
O texto lido nunca sai daqui; só o resultado da conferência.
"""

from __future__ import annotations

import difflib
import hashlib
import re
import unicodedata
from dataclasses import dataclass
from pathlib import Path

from fuad_ocr.configuracao import ErroDeConfiguracao

DIRETORIO = Path(__file__).resolve().parent
SHA256_PAGINA = "2f27ca5c21a35c5480bb489d5e06a6bc722b6a31f5549f31ab4f34fa548b5554"
SHA256_ESPERADO = "1aaf95503beec1e2dce7851c2ed443fe0d8b642dd13d7b8e0390fa4f681608dd"
TIPO = "image/png"
_FORA_DE_LETRA_E_DIGITO = re.compile(r"[^0-9a-z]+")


@dataclass(frozen=True)
class PaginaDoCanario:
    png: bytes
    esperado: str


def carregar(diretorio: Path = DIRETORIO) -> PaginaDoCanario:
    try:
        png = (diretorio / "pagina.png").read_bytes()
        esperado = (diretorio / "esperado.txt").read_bytes()
    except OSError:
        raise ErroDeConfiguracao("canario") from None
    if hashlib.sha256(png).hexdigest() != SHA256_PAGINA or hashlib.sha256(esperado).hexdigest() != SHA256_ESPERADO:
        raise ErroDeConfiguracao("canario")
    return PaginaDoCanario(png=png, esperado=esperado.decode("utf-8"))


def normalizar(texto: str) -> str:
    """Sem acentos, sem caixa, só letras e dígitos separados por um espaço."""
    sem_marcas = "".join(c for c in unicodedata.normalize("NFKD", texto) if not unicodedata.combining(c))
    return _FORA_DE_LETRA_E_DIGITO.sub(" ", sem_marcas.casefold()).strip()


def similaridade(esperado: str, lido: str) -> float:
    a, b = normalizar(esperado), normalizar(lido)
    if a == b:
        return 1.0
    return difflib.SequenceMatcher(None, a, b, autojunk=False).ratio()


def confere(esperado: str, lido: str, *, minimo: float) -> bool:
    return similaridade(esperado, lido) >= minimo
