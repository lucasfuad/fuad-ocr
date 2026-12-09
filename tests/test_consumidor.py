"""Autenticação por token de consumidor de serviço (Indexador e Pesquisa)."""

import json

import pytest

from conftest import TOKEN_INDEXADOR, TOKEN_PESQUISA, ambiente_base


async def test_token_valido_identifica_o_consumidor(montar):
    interna, _ = montar()
    resposta = await interna.get("/v1/eu", headers={"Authorization": f"Bearer {TOKEN_INDEXADOR}"})
    assert resposta.status_code == 200
    assert resposta.json() == {"id": "indexador", "nome": "Indexador"}
    assert TOKEN_INDEXADOR not in resposta.text


async def test_pedido_sem_token_e_recusado_sem_processamento(montar, painel):
    interna, _ = montar()
    resposta = await interna.post("/v1/ocr", content=b"corpo-que-nao-deve-ser-lido")
    assert resposta.status_code == 401
    assert resposta.json()["erro"] == "token_ausente"
    assert set(resposta.json()) == {"erro", "mensagem", "correlacao"}
    assert painel.chamadas_licenca == 0


@pytest.mark.parametrize(
    "token",
    ["focr_" + "x" * 40, TOKEN_INDEXADOR[:-1] + "c", "focr_curto", ""],
)
async def test_token_invalido_ou_revogado_e_recusado(montar, token):
    interna, _ = montar()
    resposta = await interna.get("/v1/eu", headers={"Authorization": f"Bearer {token}"})
    assert resposta.status_code == 401
    assert resposta.json()["erro"] in {"token_invalido", "token_ausente"}


async def test_cada_consumidor_ve_so_a_propria_identidade(montar):
    interna, _ = montar()
    indexador = await interna.get("/v1/eu", headers={"Authorization": f"Bearer {TOKEN_INDEXADOR}"})
    pesquisa = await interna.get("/v1/eu", headers={"Authorization": f"Bearer {TOKEN_PESQUISA}"})
    assert indexador.json() == {"id": "indexador", "nome": "Indexador"}
    assert pesquisa.json() == {"id": "pesquisa", "nome": "Pesquisa"}


async def test_novo_consumidor_entra_por_configuracao(montar):
    novo = "focr_" + "n" * 40
    consumidores = {"indexador": TOKEN_INDEXADOR, "acervo-teste": {"token": novo, "nome": "Acervo de teste"}}
    interna, _ = montar(ambiente_base(FUAD_OCR_CONSUMIDORES=json.dumps(consumidores)))
    resposta = await interna.get("/v1/eu", headers={"Authorization": f"Bearer {novo}"})
    assert resposta.json() == {"id": "acervo-teste", "nome": "Acervo de teste"}
    removido = await interna.get("/v1/eu", headers={"Authorization": f"Bearer {TOKEN_PESQUISA}"})
    assert removido.status_code == 401


async def test_token_de_consumidor_nao_depende_do_painel(montar, painel):
    painel.fora_do_ar = True
    interna, _ = montar()
    resposta = await interna.get("/v1/eu", headers={"Authorization": f"Bearer {TOKEN_PESQUISA}"})
    assert resposta.status_code == 200
    assert resposta.json()["id"] == "pesquisa"
    assert painel.chamadas_licenca == 0


@pytest.mark.parametrize("token", ["focr_" + "a" * 10, "sem-prefixo-" + "a" * 40])
def test_token_de_consumidor_curto_ou_sem_prefixo_impede_a_subida(token):
    from fuad_ocr.configuracao import ErroDeConfiguracao, carregar

    with pytest.raises(ErroDeConfiguracao) as erro:
        carregar(ambiente_base(FUAD_OCR_CONSUMIDORES=json.dumps({"pesquisa": token})))
    assert "pesquisa" in str(erro.value)
    assert token not in str(erro.value)


@pytest.mark.parametrize("consumidor", ["app-web", "app-desktop"])
def test_app_nao_recebe_token_de_consumidor(consumidor):
    from fuad_ocr.configuracao import ErroDeConfiguracao, carregar

    with pytest.raises(ErroDeConfiguracao) as erro:
        carregar(ambiente_base(FUAD_OCR_CONSUMIDORES=json.dumps({consumidor: "focr_" + "f" * 40})))
    assert consumidor in str(erro.value)
