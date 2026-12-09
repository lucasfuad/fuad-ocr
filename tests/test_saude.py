"""`GET /health`, sonda do worker e aviso ao monitor de alerta (Kuma)."""

from __future__ import annotations

import asyncio
import logging
from datetime import datetime

from apoio_ocr import MODELO, PESOS_SHA256, bearer, esperar, janela, jpeg
from apoio_saude import (
    KUMA_URL,
    TEXTO_DO_CANARIO,
    KumaFalso,
    WorkerComSaude,
    cronometrar,
    montar_operacao,  # noqa: F401 — fixture
)
from apoio_worker import SEGREDO, VllmFalso, ambiente_worker, montar_adaptador, pesos_falsos



async def test_saude_completa_com_worker_vivo_e_canario_em_dia(montar_operacao):
    op = montar_operacao(WorkerComSaude())
    await op.saude.sondar()
    assert await op.saude.rodar_canario() == "ok"
    resposta, duracao = await cronometrar(op.interna.get("/health"))
    assert resposta.status_code == 200 and duracao < 1.0
    assert resposta.headers["cache-control"] == "no-store"
    dados = resposta.json()
    assert dados["estado"] == "ok" and dados["gateway"] == "ok"
    assert dados["worker"]["estado"] == "ok" and dados["canario"]["estado"] == "ok"
    assert dados["canario"]["em_andamento"] is False and dados["canario"]["causa"] is None
    assert datetime.fromisoformat(dados["canario"]["ultima_leitura"]).tzinfo is not None
    assert datetime.fromisoformat(dados["worker"]["ultima_resposta"]).tzinfo is not None
    assert dados["modelo"] == MODELO and dados["pesos_sha256"] == PESOS_SHA256
    for linha in TEXTO_DO_CANARIO.splitlines():
        assert linha not in resposta.text


async def test_saude_e_metricas_so_na_escuta_interna(montar_operacao):
    op = montar_operacao(WorkerComSaude())
    assert (await op.publica.get("/health")).status_code == 404
    assert (await op.publica.get("/metrics")).status_code == 404
    assert (await op.interna.get("/metrics")).status_code == 200
    # Antes da primeira verificação, o worker é desconhecido e o estado é degradado.
    antes = await op.interna.get("/health")
    assert antes.status_code == 503
    assert antes.json()["worker"]["estado"] == "desconhecido"
    assert antes.json()["canario"]["estado"] == "pendente"


async def test_sonda_de_adaptador_anterior_conta_o_worker_como_vivo(montar_operacao):
    op = montar_operacao(WorkerComSaude(sonda="404"))
    await op.saude.sondar()
    dados = (await op.interna.get("/health")).json()
    assert dados["worker"]["estado"] == "ok"


async def test_adaptador_responde_a_sonda_com_modelo_e_pesos(tmp_path):
    pesos, ancora = pesos_falsos(tmp_path)
    vllm = VllmFalso()
    cliente, _, _ = montar_adaptador(ambiente_worker(pesos, ancora), vllm)
    pronto = await cliente.get("/v1/saude", headers={"authorization": f"Bearer {SEGREDO}"})
    assert pronto.status_code == 200
    assert pronto.json() == {"pronto": True, "modelo": MODELO, "pesos_sha256": ancora}
    assert (await cliente.get("/v1/saude")).status_code == 401
    vllm.pronto = False
    cliente_novo, _, _ = montar_adaptador(ambiente_worker(pesos, ancora), vllm)
    fora = await cliente_novo.get("/v1/saude", headers={"authorization": f"Bearer {SEGREDO}"})
    assert fora.status_code == 503 and fora.json()["erro"] == "motor_indisponivel"


async def test_worker_fora_aparece_na_hora(montar_operacao):
    worker = WorkerComSaude()
    worker.desligar()
    op = montar_operacao(worker)
    await op.saude.sondar()
    resposta, duracao = await cronometrar(op.interna.get("/health"))
    assert resposta.status_code == 503 and duracao < 1.0
    dados = resposta.json()
    assert dados["estado"] == "degradado" and dados["worker"]["estado"] == "fora"
    assert dados["worker"]["causa"] == "worker_fora"


async def test_saude_responde_rapido_com_a_sonda_presa(montar_operacao):
    op = montar_operacao(WorkerComSaude(sonda="segurar"))
    sonda = asyncio.create_task(op.saude.sondar())
    await asyncio.sleep(0.05)
    try:
        resposta, duracao = await cronometrar(op.interna.get("/health"))
        assert duracao < 1.0 and resposta.status_code == 503
    finally:
        sonda.cancel()


async def test_pedido_com_worker_fora_marca_o_worker_sem_esperar_a_sonda(montar_operacao):
    worker = WorkerComSaude()
    op = montar_operacao(worker)
    await op.saude.sondar()
    worker.desligar()
    resposta = await op.interna.post("/v1/ocr", headers=bearer(), **janela([(1, jpeg())]))
    assert resposta.status_code == 503
    assert (await op.interna.get("/health")).json()["worker"]["estado"] == "fora"


async def test_alerta_dispara_depois_das_verificacoes_seguidas(montar_operacao, caplog):
    caplog.set_level(logging.INFO)
    worker = WorkerComSaude()
    worker.desligar()
    kuma = KumaFalso()
    op = montar_operacao(worker, kuma=kuma, FUAD_OCR_ALERTA_VERIFICACOES="3")
    for _ in range(4):
        await op.saude.verificar()
    assert kuma.estados == ["up", "up", "down", "down"]
    assert kuma.avisos[2]["msg"] == "worker_fora"
    assert all(url.startswith(KUMA_URL) for url in kuma.urls)
    assert caplog.text.count("alerta_disparado causa=worker_fora") == 1
    assert "tokendekuma0007" not in caplog.text



async def test_alerta_volta_ao_normal_quando_o_worker_e_o_canario_voltam(montar_operacao, caplog):
    caplog.set_level(logging.INFO)
    worker = WorkerComSaude()
    worker.desligar()
    kuma = KumaFalso()
    op = montar_operacao(worker, kuma=kuma, FUAD_OCR_ALERTA_VERIFICACOES="2", FUAD_OCR_CANARIO_INTERVALO_S="1000")
    for _ in range(2):
        await op.saude.verificar()
    assert kuma.estados[-1] == "down"
    worker.ligar()
    await op.saude.verificar()
    assert kuma.estados[-1] == "up" and kuma.avisos[-1]["msg"] == "ok"
    resposta = await op.interna.get("/health")
    assert resposta.status_code == 200 and resposta.json()["canario"]["estado"] == "ok"
    assert caplog.text.count("alerta_recuperado") == 1
    await op.saude.verificar()
    assert caplog.text.count("alerta_recuperado") == 1


async def test_canario_que_falhou_roda_de_novo_na_verificacao_seguinte(montar_operacao):
    worker = WorkerComSaude(canario={"texto": "outra coisa"})
    op = montar_operacao(worker, FUAD_OCR_CANARIO_INTERVALO_S="1000")
    await op.saude.verificar()
    assert worker.canarios == 1
    worker.canario = {}
    await op.saude.verificar()
    assert worker.canarios == 2
    await op.saude.verificar()
    assert worker.canarios == 2


async def test_sem_url_do_kuma_o_alerta_so_vai_ao_log(montar_operacao, caplog):
    caplog.set_level(logging.INFO)
    worker = WorkerComSaude()
    worker.desligar()
    op = montar_operacao(worker, FUAD_OCR_ALERTA_VERIFICACOES="1")
    await op.saude.verificar()
    assert "alerta_disparado causa=worker_fora" in caplog.text
    worker.ligar()
    await op.saude.verificar()
    await esperar(lambda: "alerta_recuperado" in caplog.text)


async def test_painel_fora_nao_marca_o_worker_como_fora(montar_operacao, painel):
    op = montar_operacao(WorkerComSaude())
    await op.saude.sondar()
    painel.fora_do_ar = True
    resposta = await op.interna.post("/v1/ocr", headers=bearer("token-de-pessoa"), **janela([(1, jpeg())], escritorio=None))
    assert resposta.status_code == 503 and resposta.json()["erro"] == "validacao_indisponivel"
    dados = (await op.interna.get("/health")).json()
    assert dados["worker"]["estado"] == "ok"


async def test_janela_mista_com_pagina_sem_motor_marca_o_worker_como_fora(montar_operacao):
    worker = WorkerComSaude(comportamentos={"cai": {"conexao": True}})
    op = montar_operacao(worker)
    await op.saude.sondar()
    resposta = await op.interna.post("/v1/ocr", headers=bearer(), **janela([(1, jpeg()), (2, jpeg(rotulo="cai"))]))
    assert resposta.status_code == 200
    assert [p["estado"] for p in resposta.json()["paginas"]] == ["ok", "erro"]
    assert (await op.interna.get("/health")).json()["worker"]["estado"] == "fora"
