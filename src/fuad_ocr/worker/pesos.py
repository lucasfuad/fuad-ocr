"""Pesos com hash fixo: manifesto `SHA256SUMS` ancorado por um SHA-256.

O volume de pesos traz `lightonocr/` e `detector/` e um `SHA256SUMS` no formato do
`sha256sum` (`<hex>  <caminho relativo>` por linha, em ordem). A âncora,
`FUAD_OCR_PESOS_SHA256`, é o SHA-256 dos bytes do manifesto. A conferência recusa o
manifesto alterado, o arquivo divergente, ausente ou a mais e o link simbólico,
citando só o caminho relativo; nunca o conteúdo.

Uso na preparação do notebook: `python -m fuad_ocr.worker.pesos gerar <dir>`
grava o manifesto e imprime a âncora; `python -m fuad_ocr.worker.pesos conferir <dir> <âncora>`.
"""

from __future__ import annotations

import hashlib
import re
import sys
from pathlib import Path, PurePosixPath

MANIFESTO = "SHA256SUMS"
TAMANHO_DO_BLOCO = 1 << 20
_LINHA = re.compile(r"([0-9a-fA-F]{64}) [ *](.+)")


class PesosDivergentes(Exception):
    """Pesos que não conferem; `arquivo` é o caminho relativo dentro do volume."""

    def __init__(self, arquivo: str):
        super().__init__(f"pesos_divergentes arquivo={arquivo}")
        self.arquivo = arquivo


def sha256_do_arquivo(caminho: Path) -> str:
    resumo = hashlib.sha256()
    with caminho.open("rb") as arquivo:
        while bloco := arquivo.read(TAMANHO_DO_BLOCO):
            resumo.update(bloco)
    return resumo.hexdigest()


def _arquivos(diretorio: Path, manifesto: str) -> dict[str, Path]:
    """Arquivos regulares do volume, por caminho relativo; link simbólico é recusado."""
    encontrados: dict[str, Path] = {}
    for caminho in sorted(diretorio.rglob("*")):
        relativo = caminho.relative_to(diretorio).as_posix()
        if caminho.is_symlink():
            raise PesosDivergentes(relativo)
        if caminho.is_file() and relativo != manifesto:
            encontrados[relativo] = caminho
        elif not caminho.is_dir() and relativo != manifesto:
            raise PesosDivergentes(relativo)
    return encontrados


def ler_manifesto(texto: str, manifesto: str = MANIFESTO) -> dict[str, str]:
    esperados: dict[str, str] = {}
    for linha in texto.splitlines():
        if not linha.strip():
            continue
        achado = _LINHA.fullmatch(linha)
        if not achado:
            raise PesosDivergentes(manifesto)
        relativo = achado.group(2)
        partes = PurePosixPath(relativo).parts
        if relativo.startswith("/") or ".." in partes or relativo in esperados:
            raise PesosDivergentes(manifesto)
        esperados[relativo] = achado.group(1).lower()
    if not esperados:
        raise PesosDivergentes(manifesto)
    return esperados


def gerar_manifesto(diretorio: Path, manifesto: str = MANIFESTO) -> str:
    """Texto do manifesto de todos os arquivos do volume, em ordem de caminho."""
    arquivos = _arquivos(Path(diretorio), manifesto)
    return "".join(f"{sha256_do_arquivo(caminho)}  {relativo}\n" for relativo, caminho in sorted(arquivos.items()))


def conferir_pesos(diretorio: Path, ancora: str, manifesto: str = MANIFESTO) -> str:
    """Confere o volume contra o manifesto ancorado; devolve a âncora em minúsculas."""
    diretorio = Path(diretorio)
    ancora = ancora.lower()
    caminho_do_manifesto = diretorio / manifesto
    if caminho_do_manifesto.is_symlink() or not caminho_do_manifesto.is_file():
        raise PesosDivergentes(manifesto)
    bruto = caminho_do_manifesto.read_bytes()
    if hashlib.sha256(bruto).hexdigest() != ancora:
        raise PesosDivergentes(manifesto)
    try:
        esperados = ler_manifesto(bruto.decode("utf-8"), manifesto)
    except UnicodeDecodeError:
        raise PesosDivergentes(manifesto) from None
    encontrados = _arquivos(diretorio, manifesto)
    for relativo in sorted(set(esperados) | set(encontrados)):
        if relativo not in encontrados or relativo not in esperados:
            raise PesosDivergentes(relativo)
        if sha256_do_arquivo(encontrados[relativo]) != esperados[relativo]:
            raise PesosDivergentes(relativo)
    return ancora


def main(argv: list[str]) -> int:
    if len(argv) == 3 and argv[1] == "gerar":
        diretorio = Path(argv[2])
        texto = gerar_manifesto(diretorio)
        (diretorio / MANIFESTO).write_text(texto, encoding="utf-8")
        print(hashlib.sha256(texto.encode("utf-8")).hexdigest())
        return 0
    if len(argv) == 4 and argv[1] == "conferir":
        try:
            print(conferir_pesos(Path(argv[2]), argv[3]))
        except PesosDivergentes as erro:
            print(str(erro), file=sys.stderr)
            return 3
        return 0
    print("uso: python -m fuad_ocr.worker.pesos gerar <dir> | conferir <dir> <âncora>", file=sys.stderr)
    return 2


if __name__ == "__main__":
    sys.exit(main(sys.argv))
