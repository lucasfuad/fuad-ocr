"""Canário com a página sintética, semáforo sem furar fila e configuração da saúde."""

from __future__ import annotations

import asyncio
import shutil

import pytest
from hypothesis import given
from hypothesis import strategies as st

from apoio_ocr import bearer, esperar, janela, jpeg
from apoio_saude import (
    CANARIO,
    KUMA_URL,
    MARCADOR,
    TEXTO_DO_CANARIO,
    KumaFalso,
    WorkerComSaude,
    cronometrar,
    montar_operacao,  # noqa: F401 — fixture
)
from conftest import TOKEN_INDEXADOR, TOKEN_PESQUISA, ambiente_base


def test_conferencia_tolera_markdown_acentos_e_um_caractere():
    from fuad_ocr.canario import confere, similaridade

    lido = "# FUAD OCR — PÁGINA SINTÉTICA DO CANÁRIO\n\n**Esta página** existe só para conferir a leitura do motor.\n"
    lido += "Nenhum texto aqui vem de documento real.\n\nNúmeros de controle: 0123456789\nFrase de controle: o cachorro pula a cerca"
    assert confere(TEXTO_DO_CANARIO, lido, minimo=0.9)
    assert similaridade(TEXTO_DO_CANARIO, lido.replace("cachorro", "cachorr0")) >= 0.9
    assert not confere(TEXTO_DO_CANARIO, "Outra página qualquer, sem relação com o canário.", minimo=0.9)
    assert not confere(TEXTO_DO_CANARIO, "", minimo=0.9)


@given(st.text(max_size=300))
def test_similaridade_fica_entre_zero_e_um(texto):
    from fuad_ocr.canario import similaridade

    assert 0.0 <= similaridade(TEXTO_DO_CANARIO, texto) <= 1.0
    assert similaridade(texto, texto) == 1.0


def test_pagina_do_canario_alterada_ou_ausente_impede_a_subida(tmp_path):
    from fuad_ocr.canario import carregar
    from fuad_ocr.configuracao import ErroDeConfiguracao

    pagina = carregar()
    assert pagina.png.startswith(b"\x89PNG") and pagina.esperado == TEXTO_DO_CANARIO
    copia = tmp_path / "canario"
    shutil.copytree(CANARIO, copia)
    (copia / "esperado.txt").write_text(TEXTO_DO_CANARIO + "linha a mais\n", encoding="utf-8")
    with pytest.raises(ErroDeConfiguracao) as erro:
        carregar(copia)
    assert str(erro.value) == "canario"
    (copia / "esperado.txt").write_text(TEXTO_DO_CANARIO, encoding="utf-8")
    (copia / "pagina.png").unlink()
    with pytest.raises(ErroDeConfiguracao):
        carregar(copia)


async def test_canario_que_le_errado_degrada_e_alerta_sem_o_texto(montar_operacao):
    worker = WorkerComSaude(canario={"texto": f"{MARCADOR} leitura que não confere"})
    kuma = KumaFalso()
    op = montar_operacao(worker, kuma=kuma, FUAD_OCR_ALERTA_VERIFICACOES="2")
    assert await op.saude.rodar_canario() == "falhou"
    resposta = await op.interna.get("/health")
    assert resposta.status_code == 503
    dados = resposta.json()
    assert dados["estado"] == "degradado" and dados["worker"]["estado"] == "ok"
    assert dados["canario"]["estado"] == "falhou" and dados["canario"]["causa"] == "texto_divergente"
    assert MARCADOR not in resposta.text
    for _ in range(2):
        await op.saude.verificar()
    assert kuma.estados[-1] == "down" and kuma.avisos[-1]["msg"] == "canario_falhou"
    assert all(MARCADOR not in url for url in kuma.urls)


async def test_canario_com_worker_fora_falha_pela_conexao(montar_operacao):
    worker = WorkerComSaude()
    worker.desligar()
    op = montar_operacao(worker)
    assert await op.saude.rodar_canario() == "falhou"
    dados = (await op.interna.get("/health")).json()
    assert dados["canario"]["causa"] == "worker_fora" and dados["worker"]["estado"] == "fora"


def test_vagas_nao_deixa_o_canario_furar_a_fila():
    from fuad_ocr.vagas import Vagas

    async def cenario():
        vagas = Vagas(8, 0.5)
        for consumidor, quantas in (("a", 4), ("b", 3), ("c", 1)):
            for _ in range(quantas):
                assert vagas.tentar(consumidor)
        assert not vagas.tentar_sem_furar_fila("_canario")
        espera = asyncio.create_task(vagas.tomar("b"))
        await asyncio.sleep(0)
        vagas.liberar("c")
        assert not vagas.tentar_sem_furar_fila("_canario")
        await espera
        assert vagas.em_uso("b") == 4 and vagas.em_uso("_canario") == 0
        vagas.liberar("a")
        assert vagas.tentar_sem_furar_fila("_canario")
        assert not vagas.tentar_sem_furar_fila("_canario")  # a GPU encheu de novo

    asyncio.run(cenario())


async def test_canario_com_semaforo_cheio_fica_adiado_sem_marcar_o_worker(montar_operacao):
    worker = WorkerComSaude(comportamentos={"segura": {"segurar": True}})
    op = montar_operacao(worker, FUAD_OCR_CANARIO_PRAZO_S="0.3")
    await op.saude.sondar()
    pedidos = [
        asyncio.create_task(op.interna.post("/v1/ocr", headers=bearer(token), **janela([(n, jpeg(rotulo="segura")) for n in range(1, 5)])))
        for token in (TOKEN_INDEXADOR, TOKEN_PESQUISA)
    ]
    await esperar(lambda: worker.em_voo == 8)
    try:
        assert await op.saude.rodar_canario() == "adiada"
        dados = (await op.interna.get("/health")).json()
        assert dados["worker"]["estado"] == "ok"
        assert dados["canario"]["estado"] == "pendente" and dados["canario"]["adiadas"] == 1
        assert worker.canarios == 0
    finally:
        worker.liberar.set()
        await asyncio.gather(*pedidos)


async def test_canario_ocupa_uma_vaga_so(montar_operacao):
    worker = WorkerComSaude(canario={"segurar": True})
    op = montar_operacao(worker)
    rodada = asyncio.create_task(op.saude.rodar_canario())
    await esperar(lambda: worker.canarios == 1)
    assert op.saude.vagas.em_uso("_canario") == 1 and op.saude.vagas.em_uso_total == 1
    worker.liberar_canario.set()
    assert await rodada == "ok"
    assert op.saude.vagas.em_uso_total == 0


def test_configuracao_da_saude_tem_padroes_e_recusa_valor_invalido():
    from fuad_ocr.configuracao import ErroDeConfiguracao
    from fuad_ocr.saude import carregar_saude

    padrao = carregar_saude(ambiente_base())
    assert (padrao.intervalo_s, padrao.canario_intervalo_s, padrao.canario_prazo_s) == (30.0, 300.0, 60.0)
    assert (padrao.canario_similaridade, padrao.alerta_verificacoes) == (0.9, 3)
    assert padrao.kuma_push_url is None and padrao.glitchtip_dsn is None
    ajustada = carregar_saude(ambiente_base(FUAD_OCR_CANARIO_INTERVALO_S="120", FUAD_OCR_KUMA_PUSH_URL=KUMA_URL))
    assert ajustada.canario_intervalo_s == 120.0 and ajustada.kuma_push_url == KUMA_URL
    for nome, ruim in (
        ("FUAD_OCR_CANARIO_INTERVALO_S", "0"),
        ("FUAD_OCR_CANARIO_SIMILARIDADE", "1.5"),
        ("FUAD_OCR_ALERTA_VERIFICACOES", "dois"),
        ("FUAD_OCR_KUMA_PUSH_URL", "ftp://status.example.com/api/push/segredo-da-url"),
        ("FUAD_OCR_GLITCHTIP_DSN", "https://errors.example.com/sem-chave-segredo"),
    ):
        with pytest.raises(ErroDeConfiguracao) as erro:
            carregar_saude(ambiente_base(**{nome: ruim}))
        assert str(erro.value) == nome and "segredo" not in str(erro.value)


async def test_canario_lento_mostra_rodada_em_andamento_e_falha_por_tempo(montar_operacao):
    worker = WorkerComSaude(canario={"atraso": 5})
    op = montar_operacao(worker, FUAD_OCR_CANARIO_PRAZO_S="0.5")
    rodada = asyncio.create_task(op.saude.rodar_canario())
    await esperar(lambda: worker.canarios == 1)
    resposta, duracao = await cronometrar(op.interna.get("/health"))
    assert duracao < 1.0
    assert resposta.json()["canario"]["em_andamento"] is True
    assert resposta.json()["canario"]["estado"] == "pendente"
    assert await rodada == "falhou"
    dados = (await op.interna.get("/health")).json()
    assert dados["canario"]["causa"] == "prazo_esgotado" and dados["canario"]["em_andamento"] is False
    assert op.saude.vagas.em_uso_total == 0


async def test_canario_roda_no_intervalo_configurado(montar_operacao):
    worker = WorkerComSaude()
    op = montar_operacao(worker, FUAD_OCR_CANARIO_INTERVALO_S="1000")
    await op.saude.verificar()
    await op.saude.verificar()
    assert worker.canarios == 1 and worker.sondas == 2
    curto = montar_operacao(WorkerComSaude(), FUAD_OCR_CANARIO_INTERVALO_S="0.05")
    await curto.saude.verificar()
    await asyncio.sleep(0.06)
    await curto.saude.verificar()
    assert curto.worker.canarios == 2
