"""Worker real numa GPU NVIDIA: só com a GPU e o vLLM, fora da suíte comum.

Rodam com `uv run pytest -m gpu tests/test_worker_gpu.py`, de um host
com rota para o worker, com `FUAD_OCR_WORKER_URL_REAL` e `FUAD_OCR_WORKER_SEGREDO` no
ambiente. Usam só imagens sintéticas geradas aqui; nunca página real.
"""

from __future__ import annotations

import asyncio
import os
import time

import httpx
import pytest

from apoio_ocr import multipart_manual
from apoio_pdf import pdf_sintetico

pytestmark = pytest.mark.gpu

URL = os.environ.get("FUAD_OCR_WORKER_URL_REAL", "")
SEGREDO = os.environ.get("FUAD_OCR_WORKER_SEGREDO", "")
precisa_do_worker = pytest.mark.skipif(not (URL and SEGREDO), reason="sem FUAD_OCR_WORKER_URL_REAL e FUAD_OCR_WORKER_SEGREDO")


def paginas_sinteticas(quantidade: int) -> list[bytes]:
    """PNGs de páginas A4 sintéticas, rasterizadas pelo mesmo caminho do PDF."""
    import threading

    from fuad_ocr.pdf import rasterizar

    pngs: list[bytes] = []
    pdf = pdf_sintetico(quantidade, texto="pagina sintetica do ensaio do worker")
    rasterizar(
        pdf,
        paginas=quantidade,
        escala=2.0,
        max_pixels=16_000_000,
        max_lado=16_384,
        limite=time.monotonic() + 60,
        parar=threading.Event(),
        entregar=lambda numero, png, causa: pngs.append(png),
    )
    return pngs


async def ler(cliente: httpx.AsyncClient, png: bytes) -> httpx.Response:
    corpo, tipo = multipart_manual([("imagem", "image/png", png)])
    return await cliente.post(f"{URL}/v1/pagina", content=corpo, headers={"content-type": tipo, "authorization": f"Bearer {SEGREDO}"})


@precisa_do_worker
async def test_oito_paginas_em_paralelo_na_4070():
    pngs = paginas_sinteticas(8)
    async with httpx.AsyncClient(timeout=httpx.Timeout(120, connect=3)) as cliente:
        inicio = time.monotonic()
        respostas = await asyncio.gather(*[ler(cliente, png) for png in pngs])
        vazao = len(pngs) / (time.monotonic() - inicio)
    assert [r.status_code for r in respostas] == [200] * 8
    print(f"vazao_pag_s={vazao:.3f} referencia=0.48")


@precisa_do_worker
async def test_carga_sustentada_por_quinze_minutos():
    pngs = paginas_sinteticas(8)
    fim = time.monotonic() + 15 * 60
    vazoes = []
    async with httpx.AsyncClient(timeout=httpx.Timeout(120, connect=3)) as cliente:
        while time.monotonic() < fim:
            inicio = time.monotonic()
            respostas = await asyncio.gather(*[ler(cliente, png) for png in pngs])
            assert [r.status_code for r in respostas] == [200] * 8
            vazoes.append(8 / (time.monotonic() - inicio))
    print("vazoes_por_janela=" + ",".join(f"{v:.3f}" for v in vazoes))


@precisa_do_worker
async def test_hash_e_modelo_do_worker_real():
    async with httpx.AsyncClient(timeout=httpx.Timeout(120, connect=3)) as cliente:
        resposta = await ler(cliente, paginas_sinteticas(1)[0])
    assert resposta.status_code == 200
    dados = resposta.json()
    assert dados["modelo"] == "LightOnOCR-2-1B" and len(dados["pesos_sha256"]) == 64
