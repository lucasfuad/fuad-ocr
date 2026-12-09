"""Duas escutas: rótulo do consumidor pela escuta, rotas da escuta pública e prazo do desktop."""

import asyncio
import time

import pytest

from conftest import ambiente_base, eco_da_identidade

TOKEN_PESSOA = "token-de-acesso-da-pessoa-2"
ROTAS_FORA_DO_CONTRATO = [("GET", "/v1/eu"), ("GET", "/v1/uso"), ("GET", "/health"), ("GET", "/metrics")]


def bearer(token=TOKEN_PESSOA):
    return {"Authorization": f"Bearer {token}"}


async def test_host_publico_expoe_so_post_v1_ocr(montar, painel):
    painel.emitir(TOKEN_PESSOA)
    _, publica = montar(tratador_ocr=eco_da_identidade)
    for metodo, rota in ROTAS_FORA_DO_CONTRATO:
        resposta = await publica.request(metodo, rota, headers=bearer())
        assert resposta.status_code == 404, rota
        assert set(resposta.json()) == {"erro", "mensagem", "correlacao"}
    assert (await publica.post("/v1/ocr", headers=bearer())).status_code == 200


async def test_prazo_do_host_publico_responde_antes_do_corte(montar, painel):
    async def demorado(pedido, identidade):
        await asyncio.sleep(5)

    painel.emitir(TOKEN_PESSOA)
    ambiente = ambiente_base(FUAD_OCR_PRAZO_PUBLICO_S="0.3", FUAD_OCR_WORKER_TIMEOUT_CONEXAO_S="0.1")
    _, publica = montar(ambiente, tratador_ocr=demorado)
    inicio = time.monotonic()
    resposta = await publica.post("/v1/ocr", headers=bearer())
    assert time.monotonic() - inicio < 1.5
    assert resposta.status_code == 504
    assert resposta.json()["erro"] == "prazo_esgotado"
    from fuad_ocr.configuracao import carregar

    assert carregar(ambiente_base()).prazo_publico_s == 90


@pytest.mark.parametrize(
    ("claims", "entrada", "consumidor"),
    [
        ({}, "interna", "app-web"),
        ({"aud": "app-desktop", "instalacaoId": None}, "interna", "app-web"),
        ({}, "publica", "app-desktop"),
        ({"aud": "app-web", "instalacaoId": None}, "publica", "app-desktop"),
    ],
)
async def test_consumidor_do_app_vem_da_entrada(montar, painel, claims, entrada, consumidor):
    painel.emitir(TOKEN_PESSOA, contaId="esc-a", **claims)
    interna, publica = montar(tratador_ocr=eco_da_identidade)
    cliente = interna if entrada == "interna" else publica
    resposta = await cliente.post("/v1/ocr", headers=bearer())
    assert resposta.json() == {"consumidor": consumidor, "escritorio": "esc-a", "origem": "pessoa"}


@pytest.mark.parametrize(
    ("entrada", "cabecalho", "consumidor"),
    [
        ("publica", {"X-Forwarded-Host": "fuad-ocr-gateway"}, "app-desktop"),
        ("publica", {"Forwarded": "for=192.0.2.5;host=fuad-ocr-gateway"}, "app-desktop"),
        ("publica", {"Host": "fuad-ocr-gateway:8080"}, "app-desktop"),
        ("interna", {"X-Forwarded-Host": "ocr.example.com"}, "app-web"),
    ],
)
async def test_cabecalhos_de_encaminhamento_nao_mudam_o_rotulo(montar, painel, entrada, cabecalho, consumidor):
    painel.emitir(TOKEN_PESSOA, contaId="esc-a")
    interna, publica = montar(tratador_ocr=eco_da_identidade)
    cliente = interna if entrada == "interna" else publica
    resposta = await cliente.post("/v1/ocr", headers={**bearer(), **cabecalho})
    assert resposta.json() == {"consumidor": consumidor, "escritorio": "esc-a", "origem": "pessoa"}


async def test_na_escuta_publica_so_existe_post_v1_ocr_sem_ler_token(montar, painel):
    painel.emitir(TOKEN_PESSOA)
    interna, publica = montar()
    for metodo, rota in ROTAS_FORA_DO_CONTRATO:
        resposta = await publica.request(metodo, rota, headers=bearer())
        assert resposta.status_code == 404
    assert painel.chamadas_licenca == 0
    assert (await interna.get("/v1/eu", headers=bearer())).status_code == 200


@pytest.mark.parametrize(
    ("extra", "remover", "variavel"),
    [
        ({}, "FUAD_OCR_ESCUTA_PUBLICA", "FUAD_OCR_ESCUTA_PUBLICA"),
        ({"FUAD_OCR_ESCUTA": "0.0.0.0:8080"}, None, "FUAD_OCR_ESCUTA"),
        ({"FUAD_OCR_ESCUTA": "[::]:8080"}, None, "FUAD_OCR_ESCUTA"),
        ({"FUAD_OCR_ESCUTA": "127.0.0.1:8081"}, None, "FUAD_OCR_ESCUTA"),
    ],
)
def test_configuracao_das_escutas_invalida_impede_a_subida(extra, remover, variavel):
    from fuad_ocr.configuracao import ErroDeConfiguracao, carregar

    ambiente = ambiente_base(**extra)
    if remover:
        del ambiente[remover]
    with pytest.raises(ErroDeConfiguracao) as erro:
        carregar(ambiente)
    assert str(erro.value) == variavel


async def test_prazo_do_host_publico_inclui_a_validacao_no_painel(painel):
    import httpx

    from fuad_ocr.aplicacao import criar_aplicacoes
    from fuad_ocr.configuracao import carregar

    painel.emitir(TOKEN_PESSOA)
    original = painel.transporte()

    async def painel_lento(pedido):
        await asyncio.sleep(0.4)
        return original.handle_request(pedido)

    async def demorado(pedido, identidade):
        await asyncio.sleep(0.4)

    config = carregar(ambiente_base(FUAD_OCR_PRAZO_PUBLICO_S="0.6", FUAD_OCR_WORKER_TIMEOUT_CONEXAO_S="0.1"))
    apps = criar_aplicacoes(
        config, cliente_painel=httpx.AsyncClient(transport=httpx.MockTransport(painel_lento)), tratador_ocr=demorado
    )
    publica = httpx.AsyncClient(transport=httpx.ASGITransport(app=apps.publica), base_url="https://ocr.staging.example.com")
    inicio = time.monotonic()
    resposta = await publica.post("/v1/ocr", headers=bearer())
    assert time.monotonic() - inicio < 0.75
    assert resposta.status_code == 504
    assert resposta.json()["erro"] == "prazo_esgotado"
