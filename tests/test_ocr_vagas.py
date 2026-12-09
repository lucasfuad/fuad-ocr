"""Semáforo de vagas da GPU, global e por consumidor, sem fila."""

from __future__ import annotations

import asyncio

from apoio_ocr import WorkerFalso, bearer, esperar, gateway, janela, jpeg
from conftest import TOKEN_INDEXADOR, TOKEN_PESQUISA, ambiente_base


def segurando(n: int, inicio: int = 1) -> list:
    return [(k, jpeg(rotulo="segura")) for k in range(inicio, inicio + n)]


async def test_gpu_cheia_devolve_429_com_retry_after(montar, painel):
    painel.emitir("pessoa-web")
    worker = WorkerFalso({"segura": {"segurar": True}})
    interna, _, tratador = gateway(montar, worker)
    a = asyncio.create_task(interna.post("/v1/ocr", headers=bearer(TOKEN_INDEXADOR), **janela(segurando(4))))
    b = asyncio.create_task(interna.post("/v1/ocr", headers=bearer(TOKEN_PESQUISA), **janela(segurando(4))))
    await esperar(lambda: worker.em_voo == 8)
    assert tratador.vagas.em_uso_total == 8
    recusa = await interna.post("/v1/ocr", headers=bearer("pessoa-web"), **janela([(1, jpeg())], escritorio=None))
    assert recusa.status_code == 429
    assert recusa.json()["erro"] == "capacidade_esgotada"
    assert recusa.headers["Retry-After"] == "30"
    worker.liberar.set()
    assert [r.status_code for r in await asyncio.gather(a, b)] == [200, 200]
    assert tratador.vagas.em_uso_total == 0


async def test_parte_de_um_consumidor_nao_bloqueia_o_outro(montar):
    worker = WorkerFalso({"segura": {"segurar": True}})
    interna, _, tratador = gateway(montar, worker)
    a = asyncio.create_task(interna.post("/v1/ocr", headers=bearer(TOKEN_INDEXADOR), **janela(segurando(4))))
    await esperar(lambda: worker.em_voo == 4)
    b = await interna.post("/v1/ocr", headers=bearer(TOKEN_PESQUISA), **janela([(1, jpeg())]))
    assert b.status_code == 200
    de_novo = await interna.post("/v1/ocr", headers=bearer(TOKEN_INDEXADOR), **janela([(1, jpeg())]))
    assert de_novo.status_code == 429
    assert "Retry-After" in de_novo.headers
    worker.liberar.set()
    assert (await a).status_code == 200


async def test_janela_maior_que_a_parte_e_lida_inteira(montar):
    worker = WorkerFalso({"lenta": {"atraso": 0.05}})
    interna, _, tratador = gateway(montar, worker)
    resposta = await interna.post(
        "/v1/ocr", headers=bearer(), **janela([(n, jpeg(rotulo="lenta")) for n in range(1, 11)])
    )
    assert resposta.status_code == 200
    paginas = resposta.json()["paginas"]
    assert [p["numero"] for p in paginas] == list(range(1, 11))
    assert {p["estado"] for p in paginas} == {"ok"}
    assert worker.pico == 4
    assert tratador.vagas.em_uso_total == 0


async def test_parte_por_consumidor_configuravel(montar):
    worker = WorkerFalso({"segura": {"segurar": True}})
    interna, _, tratador = gateway(
        montar, worker, ambiente_base(FUAD_OCR_VAGAS_GPU="8", FUAD_OCR_PARTE_POR_CONSUMIDOR="0.25")
    )
    a = asyncio.create_task(interna.post("/v1/ocr", headers=bearer(TOKEN_INDEXADOR), **janela(segurando(2))))
    await esperar(lambda: worker.em_voo == 2)
    assert tratador.vagas.parte == 2
    recusa = await interna.post("/v1/ocr", headers=bearer(TOKEN_INDEXADOR), **janela([(1, jpeg())]))
    assert recusa.status_code == 429
    assert "Retry-After" in recusa.headers
    worker.liberar.set()
    assert (await a).status_code == 200


async def test_desktop_divide_a_gpu_como_um_consumidor(montar, painel):
    for pessoa, conta in [("pessoa-1", "esc-1"), ("pessoa-2", "esc-2"), ("pessoa-3", "esc-3"), ("pessoa-web", "esc-w")]:
        painel.emitir(pessoa, contaId=conta)
    worker = WorkerFalso({"segura": {"segurar": True}})
    interna, publica, tratador = gateway(montar, worker)
    pedidos = [
        asyncio.create_task(publica.post("/v1/ocr", headers=bearer("pessoa-1"), **janela(segurando(2), escritorio=None))),
        asyncio.create_task(publica.post("/v1/ocr", headers=bearer("pessoa-2"), **janela(segurando(1), escritorio=None))),
        asyncio.create_task(publica.post("/v1/ocr", headers=bearer("pessoa-3"), **janela(segurando(1), escritorio=None))),
    ]
    await esperar(lambda: worker.em_voo == 4)
    assert tratador.vagas.em_uso("app-desktop") == 4
    seguinte = await publica.post("/v1/ocr", headers=bearer("pessoa-1"), **janela([(9, jpeg())], escritorio=None))
    assert seguinte.status_code == 429
    assert "Retry-After" in seguinte.headers
    assert tratador.vagas.livres_para("app-web") == 4
    web = await interna.post("/v1/ocr", headers=bearer("pessoa-web"), **janela([(1, jpeg())], escritorio=None))
    assert web.status_code == 200
    worker.liberar.set()
    assert [r.status_code for r in await asyncio.gather(*pedidos)] == [200, 200, 200]


async def test_pedido_cancelado_nao_deixa_paginas_vivas(montar):
    worker = WorkerFalso({"segura": {"segurar": True}})
    ambiente = ambiente_base(FUAD_OCR_VAGAS_GPU="2")
    interna, _, tratador = gateway(montar, worker, ambiente)
    pedido = asyncio.create_task(interna.post("/v1/ocr", headers=bearer(TOKEN_INDEXADOR), **janela(segurando(3))))
    await esperar(lambda: worker.em_voo == 1)
    pedido.cancel()
    await asyncio.gather(pedido, return_exceptions=True)
    worker.liberar.set()
    await asyncio.sleep(0.2)
    assert len(worker.chamadas) == 1
    assert tratador.vagas.em_uso_total == 0
