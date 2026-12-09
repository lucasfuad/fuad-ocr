"""Varredura de todas as saídas de operação com um marcador único."""

from __future__ import annotations

import logging

from apoio_ocr import bearer, janela, jpeg
from apoio_saude import (
    ESCRITORIO,
    MARCADOR,
    GlitchtipFalso,
    KumaFalso,
    WorkerComSaude,
    montar_operacao,  # noqa: F401 — fixture
)
from conftest import TOKEN_INDEXADOR


async def test_nenhuma_saida_de_operacao_vaza_a_pagina(montar_operacao, caplog):
    caplog.set_level(logging.DEBUG)
    worker = WorkerComSaude(
        comportamentos={
            "marcada": {"texto": f"{MARCADOR} texto sintético da página " * 20},
            "quebra": {"status": 500, "corpo": f'{{"erro": "{MARCADOR}"}}'.encode()},
        },
        canario={"texto": f"{MARCADOR} leitura errada do canário"},
    )
    kuma, glitchtip = KumaFalso(), GlitchtipFalso()
    op = montar_operacao(worker, kuma=kuma, glitchtip=glitchtip, FUAD_OCR_ALERTA_VERIFICACOES="1")
    paginas = [(1, jpeg(rotulo="marcada")), (2, jpeg(rotulo="quebra")), (3, jpeg(rotulo=f"marcada-{MARCADOR}"))]
    resposta = await op.interna.post("/v1/ocr", headers=bearer(), **janela(paginas, escritorio=ESCRITORIO))
    assert resposta.status_code == 200 and MARCADOR in resposta.text
    await op.saude.verificar()
    assert kuma.estados == ["down"]
    assert op.relator.esperar(5) and glitchtip.envelopes
    saidas = {
        "health": (await op.interna.get("/health")).text,
        "metrics": (await op.interna.get("/metrics")).text,
        "logs": caplog.text,
        "kuma": "\n".join(kuma.urls),
        "glitchtip": b"\n".join(glitchtip.envelopes).decode(),
    }
    for nome, texto in saidas.items():
        for segredo in (MARCADOR, TOKEN_INDEXADOR, ESCRITORIO):
            assert segredo not in texto, f"{segredo} vazou em {nome}"


async def test_varredura_do_canario_que_le_o_marcador(montar_operacao, caplog):
    caplog.set_level(logging.DEBUG)
    worker = WorkerComSaude(canario={"texto": MARCADOR, "status": 200})
    op = montar_operacao(worker, glitchtip=GlitchtipFalso())
    assert await op.saude.rodar_canario() == "falhou"
    assert op.relator.esperar(5)
    for texto in ((await op.interna.get("/health")).text, (await op.interna.get("/metrics")).text, caplog.text):
        assert MARCADOR not in texto


async def test_worker_fora_e_erro_do_glitchtip_sem_conteudo(montar_operacao, caplog):
    caplog.set_level(logging.DEBUG)
    worker = WorkerComSaude()
    worker.desligar()
    glitchtip = GlitchtipFalso()
    op = montar_operacao(worker, glitchtip=glitchtip)
    resposta = await op.interna.post("/v1/ocr", headers=bearer(), **janela([(1, jpeg(rotulo=MARCADOR))], escritorio=ESCRITORIO))
    assert resposta.status_code == 503
    assert op.relator.esperar(5)
    tudo = caplog.text + b"\n".join(glitchtip.envelopes).decode()
    for segredo in (MARCADOR, TOKEN_INDEXADOR, ESCRITORIO):
        assert segredo not in tudo
