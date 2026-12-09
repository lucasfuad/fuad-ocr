"""`GET /metrics` com páginas, latência, vagas, recusas e estado, sem conteúdo."""

from __future__ import annotations

import asyncio

from apoio_ocr import MODELO, PESOS_SHA256, bearer, esperar, janela, jpeg
from apoio_saude import (
    ESCRITORIO,
    MARCADOR,
    WorkerComSaude,
    montar_operacao,  # noqa: F401 — fixture
    valor,
)
from conftest import TOKEN_INDEXADOR


async def metricas(op) -> str:
    resposta = await op.interna.get("/metrics")
    assert resposta.status_code == 200
    assert resposta.headers["content-type"].startswith("text/plain")
    return resposta.text


async def test_paginas_e_latencia_por_consumidor(montar_operacao, painel):
    painel.emitir("pessoa-web", contaId="esc-a", aud=None, instalacaoId="instalacao-web", features=["web", "ocr"])
    worker = WorkerComSaude(comportamentos={"curta": {"texto": "curto"}})
    op = montar_operacao(worker)
    paginas = [(1, jpeg()), (2, jpeg()), (3, jpeg()), (4, jpeg(rotulo="curta"))]
    resposta = await op.interna.post(
        "/v1/ocr",
        headers={**bearer("pessoa-web"), "X-Forwarded-Host": "ocr.example.com"},
        **janela(paginas, escritorio=None),
    )
    assert resposta.status_code == 200
    texto = await metricas(op)
    assert valor(texto, "fuad_ocr_paginas_total", consumidor="app-web", estado="ok") == 3
    assert valor(texto, "fuad_ocr_paginas_total", consumidor="app-web", estado="sem_texto_util") == 1
    assert valor(texto, "fuad_ocr_pagina_segundos_count", consumidor="app-web") == 4
    assert valor(texto, "fuad_ocr_pedido_segundos_count", consumidor="app-web") == 1


async def test_pagina_com_erro_conta_no_estado_erro(montar_operacao):
    worker = WorkerComSaude(comportamentos={"quebra": {"status": 500}})
    op = montar_operacao(worker)
    resposta = await op.interna.post("/v1/ocr", headers=bearer(), **janela([(1, jpeg()), (2, jpeg(rotulo="quebra"))]))
    assert resposta.status_code == 200
    texto = await metricas(op)
    assert valor(texto, "fuad_ocr_paginas_total", consumidor="indexador", estado="ok") == 1
    assert valor(texto, "fuad_ocr_paginas_total", consumidor="indexador", estado="erro") == 1


async def test_recusas_contadas_por_codigo_e_consumidor(montar_operacao):
    worker = WorkerComSaude(comportamentos={"segura": {"segurar": True}})
    op = montar_operacao(worker, FUAD_OCR_MAX_BYTES_PEDIDO="200000", FUAD_OCR_VAGAS_GPU="2")
    grande = await op.interna.post("/v1/ocr", headers=bearer(), **janela([(1, jpeg() + b"\x00" * 300_000)]))
    assert grande.status_code == 413
    segurado = asyncio.create_task(op.interna.post("/v1/ocr", headers=bearer(), **janela([(1, jpeg(rotulo="segura"))])))
    await esperar(lambda: worker.em_voo == 1)
    cheia = await op.interna.post("/v1/ocr", headers=bearer(), **janela([(1, jpeg())]))
    assert cheia.status_code == 429
    worker.liberar.set()
    await segurado
    worker.desligar()
    fora = await op.interna.post("/v1/ocr", headers=bearer(), **janela([(1, jpeg())]))
    assert fora.status_code == 503
    texto = await metricas(op)
    for codigo in ("413", "429", "503"):
        assert valor(texto, "fuad_ocr_recusas_total", consumidor="indexador", codigo=codigo) == 1


async def test_ocupacao_do_semaforo_no_total_e_por_consumidor(montar_operacao):
    worker = WorkerComSaude(comportamentos={"segura": {"segurar": True}})
    op = montar_operacao(worker, FUAD_OCR_VAGAS_GPU="4")
    segurado = asyncio.create_task(
        op.interna.post("/v1/ocr", headers=bearer(), **janela([(1, jpeg(rotulo="segura")), (2, jpeg(rotulo="segura"))]))
    )
    await esperar(lambda: worker.em_voo == 2)
    try:
        texto = await metricas(op)
        assert valor(texto, "fuad_ocr_vagas_em_uso", consumidor="indexador") == 2
        assert valor(texto, "fuad_ocr_vagas_em_uso_total") == 2
        assert valor(texto, "fuad_ocr_vagas_limite_total") == 4
        assert valor(texto, "fuad_ocr_vagas_limite_por_consumidor") == 2
    finally:
        worker.liberar.set()
        await segurado
    assert valor(await metricas(op), "fuad_ocr_vagas_em_uso_total") == 0


async def test_metricas_sem_texto_token_nem_escritorio(montar_operacao):
    worker = WorkerComSaude(comportamentos={"marcada": {"texto": f"{MARCADOR} " * 40}})
    op = montar_operacao(worker)
    resposta = await op.interna.post(
        "/v1/ocr", headers=bearer(), **janela([(1, jpeg(rotulo="marcada"))], escritorio=ESCRITORIO)
    )
    assert resposta.status_code == 200 and MARCADOR in resposta.text
    await op.saude.sondar()
    await op.saude.rodar_canario()
    texto = await metricas(op)
    assert MARCADOR not in texto and TOKEN_INDEXADOR not in texto and ESCRITORIO not in texto


async def test_estado_do_worker_e_modelo_como_rotulo_de_informacao(montar_operacao):
    worker = WorkerComSaude()
    op = montar_operacao(worker)
    assert valor(await metricas(op), "fuad_ocr_worker_disponivel") == 0
    await op.saude.sondar()
    assert await op.saude.rodar_canario() == "ok"
    texto = await metricas(op)
    assert valor(texto, "fuad_ocr_worker_disponivel") == 1
    assert valor(texto, "fuad_ocr_canario_ok") == 1
    assert valor(texto, "fuad_ocr_canario_rodadas_total", resultado="ok") == 1
    assert valor(texto, "fuad_ocr_modelo_info", modelo=MODELO, pesos_sha256=PESOS_SHA256) == 1
    worker.desligar()
    await op.saude.sondar()
    assert valor(await metricas(op), "fuad_ocr_worker_disponivel") == 0
