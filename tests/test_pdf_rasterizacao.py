"""Escala que cabe nos tetos, PDF arbitrário na abertura e um bitmap vivo por vez."""

from __future__ import annotations

import math
import time
import weakref

import pypdfium2
from hypothesis import given, settings
from hypothesis import strategies as st

from apoio_ocr import bearer, gateway
from apoio_pdf import A2, A4, WorkerDoPdf, dimensoes_png, pdf_sintetico, pedido_pdf

MAX_PIXELS = 16_000_000
MAX_LADO = 16_384
MARCADOR = "MARCADOR-UNICO-0005-71b3"
BASE = pdf_sintetico(3, texto=MARCADOR)


def cabe(largura: float, altura: float, escala: float) -> bool:
    w, h = math.ceil(largura * escala), math.ceil(altura * escala)
    return 1 <= w <= MAX_LADO and 1 <= h <= MAX_LADO and w * h <= MAX_PIXELS


def test_pagina_a2_tem_a_escala_reduzida_ate_caber():
    from fuad_ocr.pdf import PISO_DA_ESCALA, escala_que_cabe

    assert PISO_DA_ESCALA == 0.5
    assert not cabe(*A2, 3.0)
    escala = escala_que_cabe(*A2, escala=3.0, max_pixels=MAX_PIXELS, max_lado=MAX_LADO)
    assert escala is not None and 2.8 < escala < 2.83
    assert cabe(*A2, escala) and not cabe(*A2, escala + 1e-3)
    assert escala_que_cabe(*A4, escala=3.0, max_pixels=MAX_PIXELS, max_lado=MAX_LADO) == 3.0
    # Página estreita e muito alta: o teto de lado vale antes do de pixels.
    escala = escala_que_cabe(100, 6000, escala=3.0, max_pixels=MAX_PIXELS, max_lado=MAX_LADO)
    assert escala is not None and math.ceil(6000 * escala) <= MAX_LADO
    assert escala_que_cabe(14400, 14400, escala=3.0, max_pixels=MAX_PIXELS, max_lado=MAX_LADO) is None


@settings(max_examples=300, deadline=None)
@given(
    largura=st.floats(1, 20_000, allow_nan=False),
    altura=st.floats(1, 20_000, allow_nan=False),
    pedida=st.floats(0.5, 6, allow_nan=False),
)
def test_escala_que_cabe_por_propriedade(largura, altura, pedida):
    from fuad_ocr.pdf import escala_que_cabe

    escala = escala_que_cabe(largura, altura, escala=pedida, max_pixels=MAX_PIXELS, max_lado=MAX_LADO)
    if escala is None:
        assert not cabe(largura, altura, 0.5)
        return
    assert 0.5 <= escala <= pedida
    assert cabe(largura, altura, escala)
    if escala < pedida:
        assert not cabe(largura, altura, min(pedida, escala * (1 + 1e-6) + 1e-9))


async def test_pagina_grande_segue_para_a_leitura_dentro_dos_tetos(montar):
    worker = WorkerDoPdf()
    interna, _, _ = gateway(montar, worker)
    resposta = await interna.post("/v1/ocr", headers=bearer(), **pedido_pdf(pdf_sintetico([A2, (14400, 14400)])))
    assert resposta.status_code == 200
    paginas = resposta.json()["paginas"]
    assert [p["estado"] for p in paginas] == ["ok", "erro"]
    assert paginas[1]["causa"] == "imagem_grande_demais"
    assert len(worker.chamadas) == 1
    largura, altura = dimensoes_png(worker.chamadas[0]["imagem"])
    assert largura <= MAX_LADO and altura <= MAX_LADO and largura * altura <= MAX_PIXELS
    assert largura * altura > 15_000_000


@settings(max_examples=150, deadline=None)
@given(
    dados=st.one_of(
        st.binary(max_size=4096),
        st.integers(0, len(BASE) - 1).map(lambda n: BASE[:n]),
        st.tuples(st.integers(0, len(BASE) - 1), st.binary(min_size=1, max_size=64)).map(
            lambda par: BASE[: par[0]] + par[1] + BASE[par[0] + len(par[1]) :]
        ),
    )
)
def test_bytes_arbitrarios_nunca_derrubam_a_abertura(dados):
    from fuad_ocr.erros import ErroGateway
    from fuad_ocr.pdf import contar_paginas

    try:
        paginas = contar_paginas(dados, max_paginas=10, limite=time.monotonic() + 30)
    except ErroGateway as erro:
        assert (erro.status, erro.codigo) in {(400, "pdf_invalido"), (400, "pdf_protegido")}
        assert erro.detalhe and MARCADOR not in erro.detalhe
    else:
        assert 1 <= paginas <= 10


async def test_um_bitmap_vivo_por_vez(montar, monkeypatch):
    eventos: list[str] = []
    vivos: set[int] = set()
    vivos_ao_renderizar: list[int] = []
    renderizar = pypdfium2.PdfPage.render
    fechar = pypdfium2.PdfBitmap.close

    def render(pagina, *args, **kwargs):
        vivos_ao_renderizar.append(len(vivos))
        bitmap = renderizar(pagina, *args, **kwargs)
        chave = id(bitmap)
        vivos.add(chave)
        weakref.finalize(bitmap, vivos.discard, chave)
        eventos.append("renderizou")
        return bitmap

    def close(bitmap, *args, **kwargs):
        eventos.append("fechou")
        return fechar(bitmap, *args, **kwargs)

    monkeypatch.setattr(pypdfium2.PdfPage, "render", render)
    monkeypatch.setattr(pypdfium2.PdfBitmap, "close", close)
    worker = WorkerDoPdf()
    interna, _, _ = gateway(montar, worker)
    resposta = await interna.post("/v1/ocr", headers=bearer(), **pedido_pdf(pdf_sintetico(10)))
    assert resposta.status_code == 200
    assert len(resposta.json()["paginas"]) == 10
    assert vivos_ao_renderizar == [0] * 10
    assert eventos == ["renderizou", "fechou"] * 10
    assert vivos == set()


def test_png_da_pagina_usa_zlib_rapido_e_volta_aos_mesmos_pixels():
    import zlib

    from fuad_ocr.pdf import NIVEL_DO_ZLIB, abrir, codificar_png

    assert NIVEL_DO_ZLIB == 1  # O nível 6 passava da meta de 150 ms no p95 no servidor de teste
    documento = abrir(BASE)
    bitmap = documento[0].render(scale=1.0, rev_byteorder=True)
    png = codificar_png(bitmap)
    largura, altura = dimensoes_png(png)
    assert (largura, altura) == (bitmap.width, bitmap.height)
    inicio = png.index(b"IDAT") + 4
    comprimento = int.from_bytes(png[inicio - 8 : inicio - 4], "big")
    linhas = zlib.decompress(png[inicio : inicio + comprimento])
    memoria = memoryview(bitmap.buffer).cast("B")
    passo, tamanho = bitmap.stride, bitmap.width * 3
    esperado = b"".join(b"\x00" + memoria[y * passo : y * passo + tamanho] for y in range(bitmap.height))
    assert linhas == esperado
    bitmap.close()
    documento.close()
