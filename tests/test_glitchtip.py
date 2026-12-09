"""Erros ao GlitchTip sem conteúdo, sem atrasar o pedido, e falhas de envio contadas."""

from __future__ import annotations

import json
import logging
import time

import pytest

from apoio_ocr import bearer, janela, jpeg
from apoio_saude import (
    DSN,
    ESCRITORIO,
    MARCADOR,
    GlitchtipFalso,
    KumaFalso,
    WorkerComSaude,
    cronometrar,
    montar_operacao,  # noqa: F401 — fixture
    valor,
)
from conftest import TOKEN_INDEXADOR


def test_dsn_vira_endereco_do_envelope_e_chave():
    from fuad_ocr.glitchtip import ler_dsn

    destino = ler_dsn(DSN)
    assert destino.url == "https://errors.example.com/api/42/envelope/"
    assert destino.chave == "chavepublica0007"
    for ruim in ("https://errors.example.com/42", "https://chave@errors.example.com/", "chave@crash/42", "ftp://c@h/1"):
        with pytest.raises(ValueError):
            ler_dsn(ruim)


@pytest.fixture
def relator_com_falso():
    from fuad_ocr.glitchtip import RelatorGlitchtip

    criados = []

    def _criar(glitchtip: GlitchtipFalso, **opcoes):
        relator = RelatorGlitchtip(DSN, ambiente="homologacao", transporte=glitchtip.transporte(), **opcoes)
        relator.instalar()
        criados.append(relator)
        return relator

    yield _criar
    for relator in criados:
        relator.fechar()


async def test_excecao_no_pedido_vira_evento_com_tipo_e_pilha_sem_conteudo(montar, relator_com_falso):
    glitchtip = GlitchtipFalso()
    relator = relator_com_falso(glitchtip)

    async def explode(pedido, identidade):
        segredo_local = MARCADOR  # noqa: F841 — variável local que não pode ir ao evento
        raise RuntimeError(f"falha com {MARCADOR}")

    interna, _ = montar(tratador_ocr=explode)
    resposta = await interna.post("/v1/ocr", headers=bearer(), **janela([(1, jpeg())], escritorio=ESCRITORIO))
    assert resposta.status_code == 500
    assert relator.esperar(5)
    [evento] = glitchtip.eventos()
    assert evento["level"] == "error" and evento["logger"] == "fuad_ocr.erros"
    assert evento["message"]["formatted"].startswith("erro_interno tipo=RuntimeError")
    assert evento["environment"] == "homologacao" and evento["release"].startswith("fuad-ocr@")
    [excecao] = evento["exception"]["values"]
    assert excecao["type"] == "RuntimeError" and "value" not in excecao
    quadros = excecao["stacktrace"]["frames"]
    assert any(quadro["function"] == "explode" for quadro in quadros)
    assert all(set(quadro) <= {"filename", "function", "lineno", "module"} for quadro in quadros)
    for proibido in ("request", "user", "server_name", "contexts", "extra", "breadcrumbs"):
        assert proibido not in evento
    bruto = glitchtip.envelopes[0].decode()
    for segredo in (MARCADOR, TOKEN_INDEXADOR, ESCRITORIO, "127.0.0.1", "segredo_local"):
        assert segredo not in bruto
    assert "authorization" not in bruto.lower()
    cabecalho = glitchtip.cabecalhos[0]["x-sentry-auth"]
    assert "sentry_version=7" in cabecalho and "sentry_key=chavepublica0007" in cabecalho
    assert glitchtip.urls == ["https://errors.example.com/api/42/envelope/"]


async def test_falha_do_worker_chega_ao_glitchtip_pelo_gateway(montar_operacao):
    glitchtip = GlitchtipFalso()
    worker = WorkerComSaude(comportamentos={"quebra": {"status": 500, "corpo": MARCADOR.encode()}})
    op = montar_operacao(worker, glitchtip=glitchtip)
    resposta = await op.interna.post("/v1/ocr", headers=bearer(), **janela([(1, jpeg(rotulo="quebra"))]))
    assert resposta.status_code == 200
    assert op.relator.esperar(5)
    [evento] = glitchtip.eventos()
    assert evento["level"] == "warning" and evento["message"]["formatted"] == "falha_do_motor status=500"
    assert "exception" not in evento
    assert MARCADOR not in glitchtip.envelopes[0].decode()


def test_registro_informativo_nao_vai_ao_glitchtip(relator_com_falso):
    glitchtip = GlitchtipFalso()
    relator = relator_com_falso(glitchtip)
    logging.getLogger("fuad_ocr.acesso").info("metodo=POST rota=/v1/ocr status=200")
    logging.getLogger("outro.modulo").error("fora do gateway")
    assert relator.esperar(1)
    assert glitchtip.envelopes == []


async def test_glitchtip_fora_nao_atrasa_o_pedido_e_conta_a_falha(montar_operacao):
    glitchtip = GlitchtipFalso(falhar=True, atraso=2.0)
    worker = WorkerComSaude(comportamentos={"quebra": {"status": 500}})
    op = montar_operacao(worker, glitchtip=glitchtip)
    resposta, duracao = await cronometrar(
        op.interna.post("/v1/ocr", headers=bearer(), **janela([(1, jpeg(rotulo="quebra"))]))
    )
    assert resposta.status_code == 200 and duracao < 1.0
    _, saude = await cronometrar(op.interna.get("/health"))
    assert saude < 1.0
    assert op.relator.esperar(5)
    assert op.relator.falhas == 1
    texto = (await op.interna.get("/metrics")).text
    assert valor(texto, "fuad_ocr_envios_falhos_total", destino="glitchtip") == 1


async def test_kuma_fora_nao_derruba_a_verificacao_e_conta_a_falha(montar_operacao):
    kuma = KumaFalso(falhar=True)
    op = montar_operacao(WorkerComSaude(), kuma=kuma)
    await op.saude.verificar()
    resposta, duracao = await cronometrar(op.interna.get("/health"))
    assert resposta.status_code == 200 and duracao < 1.0
    texto = (await op.interna.get("/metrics")).text
    assert valor(texto, "fuad_ocr_envios_falhos_total", destino="kuma") == 1


def test_fila_cheia_descarta_sem_bloquear(relator_com_falso):
    glitchtip = GlitchtipFalso(atraso=0.5)
    relator = relator_com_falso(glitchtip, tamanho_da_fila=1)
    registro = logging.getLogger("fuad_ocr.teste")
    inicio = time.monotonic()
    for numero in range(6):
        registro.warning("falha_do_motor status=%d", 500 + numero)
    assert time.monotonic() - inicio < 0.2
    assert relator.esperar(5)
    assert relator.falhas >= 3
    assert len(glitchtip.envelopes) + relator.falhas == 6
    assert all(json.loads(e.split(b"\n")[0])["event_id"] for e in glitchtip.envelopes)
