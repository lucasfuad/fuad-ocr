"""Recusas claras e imediatas, sem nenhuma página chegar ao worker."""

from __future__ import annotations

import json
import logging
import os
import socket
import tempfile
import time

import httpx
import pytest
from fastapi.testclient import TestClient
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from apoio_ocr import WorkerFalso, bearer, gateway, gif, janela, jpeg, multipart_manual, p95
from conftest import TOKEN_INDEXADOR, PainelFalso, ambiente_base

MARCADOR = "MARCADOR-UNICO-0003-r9d2"
LIMITE_RECUSA_S = 1.0


async def medir(enviar, vezes: int = 20) -> tuple[httpx.Response, float]:
    tempos, resposta = [], None
    for _ in range(vezes):
        inicio = time.monotonic()
        resposta = await enviar()
        tempos.append(time.monotonic() - inicio)
    return resposta, p95(tempos)


async def test_mais_de_10_imagens_e_recusado(montar):
    worker = WorkerFalso()
    interna, _, _ = gateway(montar, worker)
    paginas = [(n, jpeg(rotulo=f"p{n}")) for n in range(1, 12)]
    resposta, tempo = await medir(lambda: interna.post("/v1/ocr", headers=bearer(), **janela(paginas)))
    assert resposta.status_code == 413
    assert resposta.json()["erro"] == "limite_paginas"
    assert resposta.json()["limite"] == 10
    assert worker.chamadas == []
    assert tempo < LIMITE_RECUSA_S


async def test_pedido_acima_de_32_mb_e_recusado(montar):
    worker = WorkerFalso()
    interna, _, _ = gateway(montar, worker)
    pedaco = 9_000_000
    paginas = [(n, jpeg(rotulo=f"p{n}") + b"\x00" * pedaco) for n in range(1, 5)]
    resposta, tempo = await medir(lambda: interna.post("/v1/ocr", headers=bearer(), **janela(paginas)), vezes=3)
    assert resposta.status_code == 413
    assert resposta.json()["erro"] == "limite_tamanho"
    assert resposta.json()["limite"] == 33_554_432
    assert tempo < LIMITE_RECUSA_S

    corpo, tipo = multipart_manual(
        [("metadados", "application/json", json.dumps({"paginas": [1, 2, 3, 4], "escritorio": "0190f0c2-0000-7000-8000-00000000e5c0"}).encode())]
        + [(f"pagina-{n}", "image/jpeg", jpeg() + b"\x00" * pedaco) for n in range(1, 5)]
    )
    enviados = 0

    async def em_pedacos():
        nonlocal enviados
        for inicio in range(0, len(corpo), 1024 * 1024):
            enviados += 1
            yield corpo[inicio : inicio + 1024 * 1024]

    resposta = await interna.post("/v1/ocr", headers={**bearer(), "Content-Type": tipo}, content=em_pedacos())
    assert resposta.status_code == 413
    assert resposta.json()["erro"] == "limite_tamanho"
    assert enviados <= 33, "o gateway leu além do limite"
    assert enviados < len(range(0, len(corpo), 1024 * 1024))
    assert worker.chamadas == []


@pytest.mark.parametrize(
    "problema, campo",
    [("imagem GIF", "paginas"), ("sem id do escritório", "escritorio"), ("número repetido", "paginas"), ("número zero", "paginas")],
)
async def test_pedido_malformado_e_recusado_com_o_campo(montar, problema, campo):
    worker = WorkerFalso()
    interna, _, _ = gateway(montar, worker)
    if problema == "imagem GIF":
        argumentos = janela([(1, gif(), "image/gif")])
    elif problema == "sem id do escritório":
        argumentos = janela([(1, jpeg())], escritorio=None)
    elif problema == "número repetido":
        argumentos = janela([(1, jpeg())], numeros=[1, 1])
    else:
        argumentos = janela([(0, jpeg())])
    resposta = await interna.post("/v1/ocr", headers=bearer(), **argumentos)
    assert resposta.status_code == 400
    assert resposta.json()["erro"] == "pedido_invalido"
    assert resposta.json()["campo"] == campo
    assert worker.chamadas == []


@settings(max_examples=120, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(numeros=st.lists(st.one_of(st.integers(-3, 14), st.booleans(), st.text(max_size=2)), max_size=13))
def test_numeros_de_pagina_arbitrarios_respeitam_o_limite(numeros):
    from fuad_ocr.aplicacao import criar_aplicacoes
    from fuad_ocr.cliente_worker import ClienteWorker
    from fuad_ocr.configuracao import carregar
    from fuad_ocr.ocr import criar_tratador_ocr

    config = carregar(ambiente_base())
    worker = WorkerFalso()
    cliente = ClienteWorker(config.worker_url, config.worker_segredo, timeout_conexao_s=1, transporte=worker.transporte())
    apps = criar_aplicacoes(
        config,
        cliente_painel=httpx.AsyncClient(transport=PainelFalso().transporte()),
        tratador_ocr=criar_tratador_ocr(config, cliente),
    )
    partes = [(n, jpeg()) for n in dict.fromkeys(n for n in numeros if type(n) is int and n >= 0)]
    with TestClient(apps.interna, raise_server_exceptions=False) as http:
        resposta = http.post("/v1/ocr", headers=bearer(), **janela(partes, numeros=numeros))
    validos = all(type(n) is int and n >= 1 for n in numeros) and len(set(numeros)) == len(numeros)
    if len(numeros) > 10 or len(partes) > 10:
        assert resposta.status_code == 413 and resposta.json()["erro"] == "limite_paginas"
    elif not numeros or not validos:
        assert resposta.status_code == 400 and resposta.json()["campo"] == "paginas"
    else:
        assert resposta.status_code == 200
        assert [p["numero"] for p in resposta.json()["paginas"]] == numeros
    if resposta.status_code != 200:
        assert worker.chamadas == []


async def test_sem_token_valido_nao_ha_processamento(montar):
    worker = WorkerFalso()
    interna, publica, tratador = gateway(montar, worker)
    argumentos = janela([(1, jpeg())])
    for cliente in (interna, publica):
        resposta, tempo = await medir(lambda: cliente.post("/v1/ocr", **argumentos))
        assert resposta.status_code == 401 and resposta.json()["erro"] == "token_ausente"
        assert tempo < LIMITE_RECUSA_S
        resposta = await cliente.post("/v1/ocr", headers=bearer("focr_" + "z" * 40), **argumentos)
        assert resposta.status_code == 401 and resposta.json()["erro"] == "token_invalido"
    assert worker.chamadas == []
    assert tratador.vagas.em_uso_total == 0


async def test_worker_fora_devolve_503_na_hora(montar):
    from fuad_ocr.configuracao import carregar
    from fuad_ocr.ocr import criar_gateway

    with socket.socket() as livre:
        livre.bind(("127.0.0.1", 0))
        porta = livre.getsockname()[1]
    ambiente = ambiente_base(FUAD_OCR_WORKER_URL=f"http://127.0.0.1:{porta}")
    apps = criar_gateway(carregar(ambiente), cliente_painel=httpx.AsyncClient(transport=PainelFalso().transporte()))
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=apps.interna), base_url="http://gateway") as interna:
        resposta, tempo = await medir(
            lambda: interna.post("/v1/ocr", headers=bearer(), **janela([(1, jpeg()), (2, jpeg())]))
        )
    assert resposta.status_code == 503
    assert resposta.json()["erro"] == "motor_indisponivel"
    assert resposta.headers["Retry-After"] == "30"
    assert tempo < LIMITE_RECUSA_S


async def test_limite_de_paginas_configuravel(montar):
    from fuad_ocr.configuracao import ErroDeConfiguracao, carregar

    worker = WorkerFalso()
    interna, _, _ = gateway(montar, worker, ambiente_base(FUAD_OCR_MAX_PAGINAS_POR_PEDIDO="5"))
    resposta = await interna.post("/v1/ocr", headers=bearer(), **janela([(n, jpeg()) for n in range(1, 7)]))
    assert resposta.status_code == 413
    assert resposta.json() | {"correlacao": "-"} == {
        "erro": "limite_paginas",
        "mensagem": resposta.json()["mensagem"],
        "correlacao": "-",
        "limite": 5,
    }
    padrao = carregar(ambiente_base())
    assert (padrao.max_paginas_por_pedido, padrao.max_bytes_pedido, padrao.vagas_gpu) == (10, 33_554_432, 8)
    assert (padrao.parte_por_consumidor, padrao.prazo_interno_s, padrao.retry_after_s) == (0.5, 120, 30)
    for nome, valor in [
        ("FUAD_OCR_MAX_PAGINAS_POR_PEDIDO", "0"),
        ("FUAD_OCR_MAX_BYTES_PEDIDO", "dez"),
        ("FUAD_OCR_VAGAS_GPU", "-1"),
        ("FUAD_OCR_PARTE_POR_CONSUMIDOR", "1.5"),
        ("FUAD_OCR_RETRY_AFTER_S", "0"),
        ("FUAD_OCR_PRAZO_PEDIDO_S", "0"),
    ]:
        with pytest.raises(ErroDeConfiguracao) as erro:
            carregar(ambiente_base(**{nome: valor}))
        assert str(erro.value) == nome


async def test_pedido_recusado_tambem_nao_deixa_conteudo(montar, caplog, tmp_path, monkeypatch):
    escritas: list[str] = []
    abrir = os.open

    def vigiar(caminho, flags, *args, **kwargs):
        if flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT):
            escritas.append(str(caminho))
        return abrir(caminho, flags, *args, **kwargs)

    worker = WorkerFalso()
    interna, _, _ = gateway(montar, worker)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(os, "open", vigiar)
    with caplog.at_level(logging.DEBUG):
        grande = await interna.post(
            "/v1/ocr", headers=bearer(), **janela([(n, jpeg(rotulo=MARCADOR)) for n in range(1, 12)])
        )
        formato = await interna.post("/v1/ocr", headers=bearer(), **janela([(1, gif(MARCADOR), "image/gif")]))
    assert (grande.status_code, formato.status_code) == (413, 400)
    assert MARCADOR not in grande.text + formato.text
    assert not any(MARCADOR in registro.getMessage() for registro in caplog.records)
    assert escritas == [] and list(tmp_path.iterdir()) == []


async def test_json_com_base64_e_recusado_no_v1(montar):
    import base64

    worker = WorkerFalso()
    interna, _, _ = gateway(montar, worker)
    resposta = await interna.post(
        "/v1/ocr",
        headers=bearer(),
        json={"paginas": [{"numero": 1, "imagem": base64.b64encode(jpeg()).decode()}], "escritorio": "0190f0c2-0000-7000-8000-00000000e5c0"},
    )
    assert resposta.status_code == 415
    assert resposta.json()["erro"] == "tipo_nao_suportado"
    assert worker.chamadas == []


async def test_metadados_e_partes_precisam_casar(montar):
    worker = WorkerFalso()
    interna, _, _ = gateway(montar, worker)
    falta_parte = await interna.post("/v1/ocr", headers=bearer(), **janela([(1, jpeg())], numeros=[1, 2]))
    sobra_parte = await interna.post("/v1/ocr", headers=bearer(), **janela([(1, jpeg()), (2, jpeg())], numeros=[1]))
    corpo, tipo = multipart_manual([("pagina-1", "image/jpeg", jpeg())])
    sem_metadados = await interna.post("/v1/ocr", headers={**bearer(), "Content-Type": tipo}, content=corpo)
    corpo, tipo = multipart_manual([("metadados", None, b"{nao e json"), ("pagina-1", "image/jpeg", jpeg())])
    metadados_quebrados = await interna.post("/v1/ocr", headers={**bearer(), "Content-Type": tipo}, content=corpo)
    sem_fronteira = await interna.post(
        "/v1/ocr", headers={**bearer(), "Content-Type": "multipart/form-data"}, content=b"qualquer"
    )
    for resposta, campo in [
        (falta_parte, "paginas"),
        (sobra_parte, "paginas"),
        (sem_metadados, "metadados"),
        (metadados_quebrados, "metadados"),
        (sem_fronteira, "corpo"),
    ]:
        assert resposta.status_code == 400
        assert resposta.json()["erro"] == "pedido_invalido"
        assert resposta.json()["campo"] == campo
    assert worker.chamadas == []


@settings(max_examples=200, deadline=None)
@given(corpo=st.binary(max_size=400))
def test_corpo_multipart_arbitrario_nunca_derruba(corpo):
    from fuad_ocr.erros import ErroGateway
    from fuad_ocr.janela import separar_partes

    for amostra in (corpo, b"--f\r\n" + corpo, b"--f\r\nContent-Disposition: form-data; name=\"x\"\r\n\r\n" + corpo):
        try:
            partes = separar_partes(amostra, b"f", max_partes=11)
        except ErroGateway as erro:
            assert erro.status in (400, 413)
        else:
            assert all(isinstance(p.dados, bytes) for p in partes)


async def test_token_de_consumidor_exige_o_escritorio(montar):
    worker = WorkerFalso()
    interna, _, _ = gateway(montar, worker)
    resposta = await interna.post("/v1/ocr", headers=bearer(TOKEN_INDEXADOR), **janela([(1, jpeg())], escritorio=None))
    assert resposta.status_code == 400
    assert resposta.json()["campo"] == "escritorio"
    vazio = await interna.post("/v1/ocr", headers=bearer(TOKEN_INDEXADOR), **janela([(1, jpeg())], escritorio=""))
    assert vazio.status_code == 400 and vazio.json()["campo"] == "escritorio"
    assert worker.chamadas == []


async def test_licenca_sem_ocr_nao_chega_a_gpu(montar, painel):
    painel.emitir("pessoa-sem-ocr", features=["web"])
    worker = WorkerFalso()
    interna, publica, tratador = gateway(montar, worker)
    for cliente in (interna, publica):
        resposta, tempo = await medir(
            lambda: cliente.post("/v1/ocr", headers=bearer("pessoa-sem-ocr"), **janela([(1, jpeg())], escritorio=None))
        )
        assert resposta.status_code == 403
        assert resposta.json()["erro"] == "licenca_sem_ocr"
        assert tempo < LIMITE_RECUSA_S
    assert worker.chamadas == []
    assert tratador.vagas.em_uso_total == 0


def test_falso_delimitador_dentro_da_imagem_nao_corta_a_parte():
    from fuad_ocr.janela import separar_partes

    imagem = b"\xff\xd8inicio\r\n--fronteira-de-testeNAO-E-DELIMITADOR\r\nfim\xff\xd9"
    corpo = (
        b"--fronteira-de-teste\r\nContent-Disposition: form-data; name=\"pagina-1\"\r\n"
        b"Content-Type: image/jpeg\r\n\r\n" + imagem + b"\r\n--fronteira-de-teste--\r\n"
    )
    partes = separar_partes(corpo, b"fronteira-de-teste", max_partes=11)
    assert [p.nome for p in partes] == ["pagina-1"]
    assert partes[0].dados == imagem
