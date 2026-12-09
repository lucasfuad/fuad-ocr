"""PDF pequeno rasterizado em memória com pypdfium2.

O PDF só é aberto a partir de `bytes` (`FPDF_LoadMemDocument64`), nunca por
caminho. O PDFium não é seguro para threads: toda chamada a ele, inclusive o
fechamento de página, bitmap e documento, passa pela `TRAVA_DO_PDFIUM`, uma
só por processo. Cada página é renderizada, codificada em PNG fora da trava e
tem o bitmap fechado antes da seguinte. Nada do arquivo vai para log, disco
ou mensagem de erro: a causa vem de uma tabela fixa por código do PDFium.
"""

from __future__ import annotations

import math
import struct
import threading
import time
import zlib
from collections.abc import Callable, Iterator
from contextlib import contextmanager

import pypdfium2 as pdfium
import pypdfium2.raw as pdfium_c

from fuad_ocr.erros import ErroGateway

TIPO_DO_PDF = "application/pdf"
TIPO_DA_PAGINA = "image/png"
PISO_DA_ESCALA = 0.5
PASSOS_DA_BISSECCAO = 48
# Nível 1: na CPU do servidor de teste o PNG com zlib 6 levava o p95 da página A4 a 281 ms (meta 150 ms);
# com o nível 1 o p95 cai para cerca de 110 ms e o PNG cresce cerca de 18%.
NIVEL_DO_ZLIB = 1
TRAVA_DO_PDFIUM = threading.Lock()

# Causa por `err_code` do PDFium (FPDF_ERR_*); 0 é o PDF que abre sem páginas.
CAUSAS_DO_PDFIUM = {
    0: "o PDF não tem páginas",
    1: "erro desconhecido",
    2: "arquivo ilegível",
    3: "formato inválido ou arquivo corrompido",
    4: "senha exigida",
    5: "esquema de segurança não suportado",
    6: "página inválida",
}
CODIGOS_DE_PROTECAO = {4, 5}

# Entrega de uma página ao chamador: (número, PNG ou `None`, causa do erro ou `None`).
Entrega = Callable[[int, bytes | None, str | None], None]


class SemTempo(Exception):
    """O prazo do pedido acabou antes de a trava do PDFium ficar livre."""


@contextmanager
def _pdfium(limite: float | None) -> Iterator[None]:
    """Uma chamada ao PDFium por vez no processo; espera a trava até `limite` (`time.monotonic`)."""
    if limite is None:
        TRAVA_DO_PDFIUM.acquire()
    elif not TRAVA_DO_PDFIUM.acquire(timeout=max(0.0, limite - time.monotonic())):
        raise SemTempo
    try:
        yield
    finally:
        TRAVA_DO_PDFIUM.release()


def _recusa(codigo_do_pdfium: int) -> ErroGateway:
    causa = CAUSAS_DO_PDFIUM.get(codigo_do_pdfium, CAUSAS_DO_PDFIUM[1])
    codigo = "pdf_protegido" if codigo_do_pdfium in CODIGOS_DE_PROTECAO else "pdf_invalido"
    return ErroGateway(400, codigo, detalhe=causa)


def abrir(dados: bytes) -> pdfium.PdfDocument:
    """Abre o PDF em memória; chamar com a trava. Recusa (400) o que não abre ou não tem páginas.

    O `PdfDocument(bytes)` do pypdfium2 deixa aberto o documento sem páginas que
    recusa; aqui ele é fechado antes da recusa. Quem chama mantém `dados` vivo
    enquanto o documento estiver aberto (o PDFium não copia o buffer).
    """
    bruto = pdfium_c.FPDF_LoadMemDocument64(dados, len(dados), None)
    if not bruto:
        raise _recusa(pdfium_c.FPDF_GetLastError())
    if pdfium_c.FPDF_GetPageCount(bruto) < 1:
        pdfium_c.FPDF_CloseDocument(bruto)
        raise _recusa(0)
    return pdfium.PdfDocument(bruto)


def contar_paginas(dados: bytes, *, max_paginas: int, limite: float | None = None) -> int:
    """Número de páginas do PDF; `400` se não abrir e `413 limite_paginas` acima do limite."""
    try:
        with _pdfium(limite):
            documento = abrir(dados)
            try:
                paginas = len(documento)
            finally:
                documento.close()
    except SemTempo:
        raise ErroGateway(504, "prazo_esgotado") from None
    if paginas > max_paginas:
        raise ErroGateway(413, "limite_paginas", extras={"limite": max_paginas})
    return paginas


def _cabe(largura: float, altura: float, escala: float, max_pixels: int, max_lado: int) -> bool:
    w, h = math.ceil(largura * escala), math.ceil(altura * escala)
    return 1 <= w <= max_lado and 1 <= h <= max_lado and w * h <= max_pixels


def escala_que_cabe(largura: float, altura: float, *, escala: float, max_pixels: int, max_lado: int) -> float | None:
    """A escala pedida, se a página couber; senão a maior escala que cabe, por bissecção até o piso.

    Mesma regra do `escalaMaximaQueCabe` do app cliente: dimensões arredondadas para
    cima, teto de lado e de pixels, piso de 0,5. `None` quando nem o piso cabe.
    """
    if not all(math.isfinite(v) and v > 0 for v in (largura, altura, escala)):
        return None
    if _cabe(largura, altura, escala, max_pixels, max_lado):
        return escala
    if escala < PISO_DA_ESCALA or not _cabe(largura, altura, PISO_DA_ESCALA, max_pixels, max_lado):
        return None
    baixo, alto = PISO_DA_ESCALA, escala
    for _ in range(PASSOS_DA_BISSECCAO):
        meio = (baixo + alto) / 2
        if _cabe(largura, altura, meio, max_pixels, max_lado):
            baixo = meio
        else:
            alto = meio
    return baixo


def _pedaco_png(tipo: bytes, dados: bytes) -> bytes:
    return struct.pack(">I", len(dados)) + tipo + dados + struct.pack(">I", zlib.crc32(tipo + dados))


def codificar_png(bitmap: pdfium.PdfBitmap) -> bytes:
    """PNG RGB de 8 bits a partir do buffer do bitmap (`rev_byteorder=True`), filtro 0 por linha."""
    if bitmap.n_channels != 3:
        raise ValueError("bitmap fora do formato RGB")
    largura, altura, passo = bitmap.width, bitmap.height, bitmap.stride
    memoria = memoryview(bitmap.buffer).cast("B")
    compressor = zlib.compressobj(NIVEL_DO_ZLIB)
    partes = []
    tamanho_da_linha = largura * 3
    for y in range(altura):
        inicio = y * passo
        partes.append(compressor.compress(b"\x00" + memoria[inicio : inicio + tamanho_da_linha]))
    partes.append(compressor.flush())
    cabecalho = struct.pack(">IIBBBBB", largura, altura, 8, 2, 0, 0, 0)
    return (
        b"\x89PNG\r\n\x1a\n"
        + _pedaco_png(b"IHDR", cabecalho)
        + _pedaco_png(b"IDAT", b"".join(partes))
        + _pedaco_png(b"IEND", b"")
    )


def _renderizar(documento: pdfium.PdfDocument, indice: int, escala: float, max_pixels: int, max_lado: int):
    """Carrega, mede, renderiza e fecha a página; chamar com a trava. Devolve (bitmap, causa)."""
    pagina = documento[indice]
    try:
        largura, altura = pagina.get_size()
        escala_da_pagina = escala_que_cabe(largura, altura, escala=escala, max_pixels=max_pixels, max_lado=max_lado)
        if escala_da_pagina is None:
            return None, "imagem_grande_demais"
        return pagina.render(scale=escala_da_pagina, rev_byteorder=True), None
    finally:
        pagina.close()


def rasterizar(
    dados: bytes,
    *,
    paginas: int,
    escala: float,
    max_pixels: int,
    max_lado: int,
    limite: float,
    parar: threading.Event,
    entregar: Entrega,
) -> None:
    """Rasteriza as `paginas` em ordem, entregando cada PNG assim que é codificado.

    Roda numa thread. Para no prazo (`limite`, em `time.monotonic`) ou quando
    `parar` é marcado, e entrega `prazo_esgotado` às páginas que faltarem. A
    página que falha volta `imagem_invalida`, e a que não cabe nem no piso da
    escala volta `imagem_grande_demais`; as demais seguem.
    """
    causa_das_restantes = "prazo_esgotado"
    proxima = 1
    try:
        with _pdfium(limite):
            documento = abrir(dados)
            try:
                documento.init_forms()
            except Exception:  # noqa: BLE001 — sem formulário desenhado, a página ainda é lida
                pass
    except SemTempo:
        documento = None
    except ErroGateway:
        documento, causa_das_restantes = None, "imagem_invalida"
    if documento is not None:
        try:
            for numero in range(1, paginas + 1):
                if parar.is_set() or time.monotonic() >= limite:
                    break
                bitmap, causa = None, None
                try:
                    with _pdfium(limite):
                        try:
                            bitmap, causa = _renderizar(documento, numero - 1, escala, max_pixels, max_lado)
                        except Exception:  # noqa: BLE001 — a página que falha não derruba as outras
                            causa = "imagem_invalida"
                except SemTempo:
                    break
                png = None
                if bitmap is not None:
                    try:
                        png = codificar_png(bitmap)
                    except Exception:  # noqa: BLE001
                        causa = "imagem_invalida"
                    finally:
                        with _pdfium(None):
                            bitmap.close()
                        del bitmap
                entregar(numero, png, causa)
                proxima = numero + 1
        finally:
            with _pdfium(None):
                documento.close()
    for restante in range(proxima, paginas + 1):
        entregar(restante, None, causa_das_restantes)
