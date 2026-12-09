"""Registro só por metadados, envelope de erro e robustez do cabeçalho de autenticação."""

import logging

import httpx
from fastapi.testclient import TestClient
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from conftest import TOKEN_INDEXADOR, TOKEN_PESQUISA, PainelFalso, ambiente_base

MARCADOR = "MARCADOR-UNICO-7f3a9c"


def apps_sincronas(tratador_ocr=None):
    from fuad_ocr.aplicacao import criar_aplicacoes
    from fuad_ocr.configuracao import carregar

    painel = PainelFalso()
    opcoes = {"tratador_ocr": tratador_ocr} if tratador_ocr else {}
    apps = criar_aplicacoes(
        carregar(ambiente_base()), cliente_painel=httpx.AsyncClient(transport=painel.transporte()), **opcoes
    )
    return apps


def linhas_de_log(caplog):
    return [registro.getMessage() for registro in caplog.records]


async def test_log_de_acesso_nunca_contem_corpo_nem_token(montar, caplog):
    token = "focr_" + MARCADOR + "x" * 20
    import json

    interna, _ = montar(ambiente_base(FUAD_OCR_CONSUMIDORES=json.dumps({"indexador": token})))
    with caplog.at_level(logging.INFO, logger="fuad_ocr"):
        await interna.post("/v1/ocr", headers={"Authorization": f"Bearer {token}"}, content=MARCADOR.encode())
        await interna.get("/v1/eu", headers={"Authorization": f"Bearer {token}"})
    acesso = [r.getMessage() for r in caplog.records if r.name == "fuad_ocr.acesso"]
    assert len(acesso) == 2
    assert all("metodo=" in l and "rota=" in l and "status=" in l and "duracao_ms=" in l for l in acesso)
    assert "consumidor=indexador" in acesso[1]
    assert not any(MARCADOR in l for l in linhas_de_log(caplog))


@settings(max_examples=150, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(valor=st.text(alphabet=st.characters(min_codepoint=32, max_codepoint=126), max_size=120))
def test_cabecalho_authorization_arbitrario_nunca_derruba(valor):
    apps = apps_sincronas()
    registros = []
    manipulador = logging.Handler()
    manipulador.emit = lambda r: registros.append(r.getMessage())
    logging.getLogger("fuad_ocr").addHandler(manipulador)
    try:
        with TestClient(apps.interna, raise_server_exceptions=False) as cliente:
            resposta = cliente.get("/v1/eu", headers={"Authorization": valor})
    finally:
        logging.getLogger("fuad_ocr").removeHandler(manipulador)
    esperado = 200 if valor in (f"Bearer {TOKEN_INDEXADOR}", f"Bearer {TOKEN_PESQUISA}") else 401
    assert resposta.status_code == esperado
    if len(valor.strip()) >= 8:
        assert not any(valor.strip() in r for r in registros)


def test_erro_interno_nao_vaza_conteudo(caplog):
    async def explode(pedido, identidade):
        corpo = await pedido.body()
        raise RuntimeError(f"falha ao tratar {corpo!r}")

    apps = apps_sincronas(tratador_ocr=explode)
    with caplog.at_level(logging.DEBUG, logger="fuad_ocr"):
        with TestClient(apps.interna, raise_server_exceptions=False) as cliente:
            resposta = cliente.post(
                "/v1/ocr", headers={"Authorization": f"Bearer {TOKEN_INDEXADOR}"}, content=MARCADOR.encode()
            )
    assert resposta.status_code == 500
    assert resposta.json()["erro"] == "erro_interno"
    assert resposta.json()["correlacao"]
    assert MARCADOR not in resposta.text
    assert not any(MARCADOR in l for l in linhas_de_log(caplog))
    assert not any(MARCADOR in (r.exc_text or "") for r in caplog.records)
