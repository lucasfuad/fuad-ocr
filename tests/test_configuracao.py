"""Configuração por ambiente: subida recusada com variável ausente ou inválida."""

import pytest

from conftest import ambiente_base


def carregar(ambiente):
    from fuad_ocr.configuracao import carregar as _carregar

    return _carregar(ambiente)


def erro_de_configuracao():
    from fuad_ocr.configuracao import ErroDeConfiguracao

    return ErroDeConfiguracao


@pytest.mark.parametrize(
    "variavel",
    ["FUAD_OCR_AMBIENTE", "FUAD_OCR_ESCUTA", "FUAD_OCR_ESCUTA_PUBLICA", "FUAD_OCR_WORKER_URL", "FUAD_OCR_WORKER_SEGREDO"],
)
def test_variavel_obrigatoria_ausente_impede_a_subida(variavel):
    ambiente = ambiente_base()
    segredo = ambiente["FUAD_OCR_WORKER_SEGREDO"]
    del ambiente[variavel]
    with pytest.raises(erro_de_configuracao()) as erro:
        carregar(ambiente)
    assert variavel in str(erro.value)
    assert segredo not in str(erro.value)


@pytest.mark.parametrize("valor", ["0", "-1", "abc", "90", "120"])
def test_tempo_de_conexao_invalido_impede_a_subida(valor):
    with pytest.raises(erro_de_configuracao()) as erro:
        carregar(ambiente_base(FUAD_OCR_WORKER_TIMEOUT_CONEXAO_S=valor))
    assert str(erro.value) == "FUAD_OCR_WORKER_TIMEOUT_CONEXAO_S"


def test_endereco_do_worker_e_ip_fixo_em_producao():
    with pytest.raises(erro_de_configuracao()) as erro:
        carregar(ambiente_base(FUAD_OCR_AMBIENTE="producao", FUAD_OCR_WORKER_URL="http://worker-ocr.interno:8090"))
    assert str(erro.value) == "FUAD_OCR_WORKER_URL"
    config = carregar(ambiente_base(FUAD_OCR_AMBIENTE="producao", FUAD_OCR_WORKER_URL="http://192.0.2.2:8090"))
    assert config.worker_url == "http://192.0.2.2:8090"
    assert config.worker_timeout_conexao_s == 3
