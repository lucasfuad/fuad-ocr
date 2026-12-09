"""Adaptador do worker: `POST /v1/pagina` com o vLLM falso e o detector falso.

O vLLM fica do lado de fora, por `httpx.MockTransport`; o adaptador, a conferência de
origem e de segredo, o parser de multipart e o `alinhamento` são os reais.
"""

from __future__ import annotations

import asyncio
import logging
import os
import time

import httpx
import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from apoio_ocr import MODELO, TOKEN_INDEXADOR, bearer, janela, jpeg, png, webp
from apoio_worker import (
    GATEWAY,
    OUTRO_NO,
    SEGREDO,
    DetectorFalso,
    VllmFalso,
    ambiente_worker,
    montar_adaptador,
    pagina,
    pesos_falsos,
)
from conftest import ambiente_base

MARCADOR = "MARCADOR-UNICO-0002-7f3a"


def vigiar_escritas(monkeypatch) -> list[str]:
    escritas: list[str] = []
    abrir = os.open

    def vigiar(caminho, flags, *args, **kwargs):
        if flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT):
            escritas.append(str(caminho))
        return abrir(caminho, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", vigiar)
    return escritas


async def test_gateway_recebe_texto_modelo_e_hash(tmp_path, montar):
    pesos, ancora = pesos_falsos(tmp_path)
    vllm = VllmFalso()
    detector = DetectorFalso()
    cliente, app, _ = montar_adaptador(ambiente_worker(pesos, ancora), vllm, detector)
    corpo, cabecalhos = pagina(rotulo="pagina-sintetica")
    resposta = await cliente.post("/v1/pagina", content=corpo, headers=cabecalhos)
    assert resposta.status_code == 200
    dados = resposta.json()
    assert dados["modelo"] == MODELO == "LightOnOCR-2-1B"
    assert dados["pesos_sha256"] == ancora
    assert dados["texto"].startswith("# Página sintética")
    assert isinstance(dados["linhas"], list) and dados["linhas"]
    assert all(set(linha) == {"ini", "fim", "caixa", "confianca"} for linha in dados["linhas"])
    assert detector.chamadas == 1
    # O pedido ao vLLM: loopback, modelo servido, temperatura 0, logprobs e só a imagem.
    assert vllm.urls[-1] == "http://127.0.0.1:8000/v1/chat/completions"
    enviado = vllm.pedidos[0]
    assert enviado["model"] == MODELO and enviado["temperature"] == 0 and enviado["logprobs"] is True
    assert enviado["max_tokens"] == 4096
    assert [parte["type"] for parte in enviado["messages"][0]["content"]] == ["image_url"]
    assert enviado["messages"][0]["content"][0]["image_url"]["url"].startswith("data:image/png;base64,")

    # O contrato casa com o gateway real da O `ClienteWorker` fala com o adaptador.
    from fuad_ocr.cliente_worker import ClienteWorker
    from fuad_ocr.configuracao import carregar
    from fuad_ocr.ocr import criar_tratador_ocr

    ambiente = ambiente_base(FUAD_OCR_WORKER_SEGREDO=SEGREDO)
    config = carregar(ambiente)
    canal = ClienteWorker(
        config.worker_url,
        config.worker_segredo,
        timeout_conexao_s=config.worker_timeout_conexao_s,
        transporte=httpx.ASGITransport(app=app, client=(GATEWAY, 50000)),
    )
    interna, _ = montar(ambiente, tratador_ocr=criar_tratador_ocr(config, canal))
    resposta = await interna.post("/v1/ocr", headers=bearer(TOKEN_INDEXADOR), **janela([(1, png(1000, 1400, "p1"), "image/png")]))
    assert resposta.status_code == 200, resposta.text
    corpo_v1 = resposta.json()
    assert corpo_v1["paginas"][0]["estado"] == "ok"
    assert corpo_v1["modelo"] == {"nome": MODELO, "revisao": ancora[:32]}


async def test_oito_paginas_ao_mesmo_tempo_no_vllm(tmp_path):
    pesos, ancora = pesos_falsos(tmp_path)
    vllm = VllmFalso(comportamentos={"pg": {"atraso": 0.05}})
    cliente, _, _ = montar_adaptador(ambiente_worker(pesos, ancora), vllm, DetectorFalso())
    inicio = time.monotonic()
    respostas = await asyncio.gather(
        *[cliente.post("/v1/pagina", content=c, headers=h) for c, h in (pagina(rotulo=f"pg-{i}") for i in range(10))]
    )
    vazao = len(respostas) / (time.monotonic() - inicio)
    assert [r.status_code for r in respostas] == [200] * 10
    # Até 8 páginas no vLLM ao mesmo tempo (FUAD_OCR_WORKER_VAGAS); as outras esperam a vaga.
    assert vllm.pico == 8
    assert vazao > 0


async def test_no_da_rede_privada_que_nao_e_o_gateway_e_recusado(tmp_path):
    pesos, ancora = pesos_falsos(tmp_path)
    vllm = VllmFalso()
    detector = DetectorFalso()
    ambiente = ambiente_worker(pesos, ancora)
    cliente, _, _ = montar_adaptador(ambiente, vllm, detector, origem=OUTRO_NO)
    corpo, cabecalhos = pagina(rotulo="de-outro-no")
    resposta = await cliente.post("/v1/pagina", content=corpo, headers=cabecalhos)
    assert resposta.status_code == 403
    assert resposta.json()["erro"] == "origem_recusada"
    assert vllm.pedidos == [] and detector.chamadas == 0
    # O gateway pela forma IPv6 mapeada continua aceito.
    mapeado, _, _ = montar_adaptador(ambiente, vllm, detector, origem=f"::ffff:{GATEWAY}")
    assert (await mapeado.post("/v1/pagina", content=corpo, headers=cabecalhos)).status_code == 200


async def test_segredo_divergente_e_recusado_sem_log_de_corpo(tmp_path, caplog):
    caplog.set_level(logging.DEBUG)
    pesos, ancora = pesos_falsos(tmp_path)
    vllm = VllmFalso()
    cliente, _, _ = montar_adaptador(ambiente_worker(pesos, ancora), vllm, DetectorFalso())
    corpo, cabecalhos = pagina(rotulo=MARCADOR)
    errado = {**cabecalhos, "authorization": "Bearer " + "x" * 49}
    resposta = await cliente.post("/v1/pagina", content=corpo, headers=errado)
    assert resposta.status_code == 401
    assert resposta.json()["erro"] == "segredo_invalido"
    sem = {k: v for k, v in cabecalhos.items() if k != "authorization"}
    assert (await cliente.post("/v1/pagina", content=corpo, headers=sem)).json()["erro"] == "segredo_invalido"
    assert vllm.pedidos == []
    assert MARCADOR not in caplog.text and SEGREDO not in caplog.text


async def test_mesmos_pesos_mesmo_hash_apos_reinicio(tmp_path):
    pesos, ancora = pesos_falsos(tmp_path)
    ambiente = ambiente_worker(pesos, ancora)
    vistos = []
    for _ in range(2):  # duas subidas do adaptador com o mesmo volume
        cliente, _, _ = montar_adaptador(ambiente, VllmFalso(), DetectorFalso())
        corpo, cabecalhos = pagina(rotulo="reinicio")
        dados = (await cliente.post("/v1/pagina", content=corpo, headers=cabecalhos)).json()
        vistos.append((dados["modelo"], dados["pesos_sha256"]))
    assert vistos[0] == vistos[1] == (MODELO, ancora)


async def test_pagina_marcada_nao_deixa_rastro(tmp_path, caplog, monkeypatch):
    caplog.set_level(logging.DEBUG)
    pesos, ancora = pesos_falsos(tmp_path)
    vllm = VllmFalso(comportamentos={MARCADOR: {"texto": f"Texto com {MARCADOR} e letras suficientes. " * 4}})
    detector = DetectorFalso()
    cliente, _, _ = montar_adaptador(ambiente_worker(pesos, ancora), vllm, detector)
    escritas = vigiar_escritas(monkeypatch)
    corpo, cabecalhos = pagina(rotulo=MARCADOR)
    resposta = await cliente.post("/v1/pagina", content=corpo, headers=cabecalhos)
    assert resposta.status_code == 200 and MARCADOR in resposta.json()["texto"]
    # Falhas do vLLM e do detector também não levam conteúdo ao log.
    detector.falhar = True
    vllm.comportamentos[MARCADOR] = {"status": 500, "corpo": f'{{"message": "{MARCADOR}"}}'.encode()}
    falha = await cliente.post("/v1/pagina", content=corpo, headers=cabecalhos)
    assert falha.status_code == 502 and falha.json()["erro"] == "falha_do_motor"
    assert MARCADOR not in falha.text
    assert MARCADOR not in caplog.text
    assert "falha do detector com conteúdo" not in caplog.text
    assert escritas == []


@settings(max_examples=120, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(
    dados=st.one_of(
        st.binary(max_size=2048),
        st.builds(lambda b: b"\x89PNG\r\n\x1a\n" + b, st.binary(max_size=64)),
        st.builds(lambda b: b"\xff\xd8" + b, st.binary(max_size=64)),
    ),
    tipo=st.sampled_from(["image/png", "image/jpeg", "image/webp", "image/gif", "application/pdf"]),
    cru=st.booleans(),
)
def test_imagem_arbitraria_nao_derruba_o_worker(tmp_path_factory, monkeypatch, dados, tipo, cru):
    pesos, ancora = pesos_falsos(tmp_path_factory.mktemp("pesos"))
    vllm = VllmFalso()

    async def cenario():
        cliente, _, _ = montar_adaptador(ambiente_worker(pesos, ancora), vllm, DetectorFalso())
        escritas = vigiar_escritas(monkeypatch)
        if cru:  # corpo arbitrário, sem multipart válido
            cabecalhos = {"content-type": "multipart/form-data; boundary=fronteira-de-teste", "authorization": f"Bearer {SEGREDO}"}
            resposta = await cliente.post("/v1/pagina", content=dados, headers=cabecalhos)
        else:
            corpo, cabecalhos = pagina(dados, tipo)
            resposta = await cliente.post("/v1/pagina", content=corpo, headers=cabecalhos)
        assert resposta.status_code in (200, 400, 413, 415, 422), resposta.text
        assert resposta.json().get("erro") != "erro_interno"
        # O processo segue atendendo: uma página válida depois da arbitrária.
        corpo, cabecalhos = pagina(rotulo="depois")
        assert (await cliente.post("/v1/pagina", content=corpo, headers=cabecalhos)).status_code == 200
        assert escritas == []

    asyncio.run(cenario())


async def test_imagens_invalidas_voltam_422_e_o_contrato_de_erros(tmp_path):
    pesos, ancora = pesos_falsos(tmp_path)
    vllm = VllmFalso(comportamentos={"recusada": {"status": 400}, "fora": {"conexao": True}})
    cliente, _, _ = montar_adaptador(ambiente_worker(pesos, ancora), vllm, DetectorFalso())
    for dados, tipo in [(b"nao-e-imagem", "image/png"), (png(20000, 20000), "image/png"), (b"GIF89a", "image/gif")]:
        corpo, cabecalhos = pagina(dados, tipo)
        resposta = await cliente.post("/v1/pagina", content=corpo, headers=cabecalhos)
        assert (resposta.status_code, resposta.json()["erro"]) == (422, "imagem_invalida")
    corpo, cabecalhos = pagina(jpeg(800, 1000, "recusada"), "image/jpeg")
    assert (await cliente.post("/v1/pagina", content=corpo, headers=cabecalhos)).status_code == 422
    corpo, cabecalhos = pagina(webp(800, 1000, "fora"), "image/webp")
    indisponivel = await cliente.post("/v1/pagina", content=corpo, headers=cabecalhos)
    assert (indisponivel.status_code, indisponivel.json()["erro"]) == (503, "motor_indisponivel")


async def test_vllm_ainda_nao_pronto_devolve_503(tmp_path):
    pesos, ancora = pesos_falsos(tmp_path)
    vllm = VllmFalso(pronto=False)
    cliente, _, _ = montar_adaptador(ambiente_worker(pesos, ancora), vllm, DetectorFalso())
    corpo, cabecalhos = pagina(rotulo="cedo")
    resposta = await cliente.post("/v1/pagina", content=corpo, headers=cabecalhos)
    assert (resposta.status_code, resposta.json()["erro"]) == (503, "motor_indisponivel")
    assert vllm.pedidos == []
    vllm.pronto = True
    assert (await cliente.post("/v1/pagina", content=corpo, headers=cabecalhos)).status_code == 200


async def test_janelas_seguidas_sem_falha_nem_vaga_presa(tmp_path):
    pesos, ancora = pesos_falsos(tmp_path)
    vllm = VllmFalso(comportamentos={"pg": {"atraso": 0.002}})
    cliente, _, _ = montar_adaptador(ambiente_worker(pesos, ancora), vllm, DetectorFalso())
    vazoes = []
    for janela_n in range(25):
        inicio = time.monotonic()
        respostas = await asyncio.gather(
            *[cliente.post("/v1/pagina", content=c, headers=h) for c, h in (pagina(rotulo=f"pg-{janela_n}-{i}") for i in range(8))]
        )
        assert [r.status_code for r in respostas] == [200] * 8
        vazoes.append(8 / (time.monotonic() - inicio))
    assert len(vazoes) == 25 and vllm.em_voo == 0 and vllm.pico <= 8


async def test_detector_ausente_deixa_o_worker_de_pe(tmp_path, monkeypatch, caplog):
    import builtins

    from fuad_ocr.worker.configuracao import carregar_worker
    from fuad_ocr.worker.detector import criar_detector

    original = builtins.__import__

    def sem_paddle(nome, *args, **kwargs):
        if nome.split(".")[0] in {"paddleocr", "paddle", "cv2", "numpy"}:
            raise ImportError(nome)
        return original(nome, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", sem_paddle)
    pesos, ancora = pesos_falsos(tmp_path)
    caplog.set_level(logging.INFO)
    assert criar_detector(carregar_worker(ambiente_worker(pesos, ancora))) is None
    assert "detector_indisponivel" in caplog.text
    assert criar_detector(carregar_worker(ambiente_worker(pesos, ancora, FUAD_OCR_DETECTOR_LIGADO="0"))) is None


def test_detector_sobe_sem_onednn_na_cpu(tmp_path, monkeypatch):
    import sys
    import types

    from fuad_ocr.worker.configuracao import carregar_worker
    from fuad_ocr.worker.detector import criar_detector

    criados = []

    class TextDetection:
        def __init__(self, **kwargs):
            criados.append(kwargs)

    for nome, modulo in {
        "paddleocr": types.SimpleNamespace(TextDetection=TextDetection),
        "cv2": types.ModuleType("cv2"),
        "numpy": types.ModuleType("numpy"),
    }.items():
        monkeypatch.setitem(sys.modules, nome, modulo)
    pesos, ancora = pesos_falsos(tmp_path)
    assert criar_detector(carregar_worker(ambiente_worker(pesos, ancora))) is not None
    # oneDNN ligado faz o paddlepaddle 3.3 falhar em toda página.
    assert criados == [
        {
            "model_name": "PP-OCRv6_small_det",
            "model_dir": str(pesos / "detector"),
            "device": "cpu",
            "enable_mkldnn": False,
        }
    ]


def test_configuracao_do_worker_recusa_valores_inseguros(tmp_path):
    from fuad_ocr.configuracao import ErroDeConfiguracao
    from fuad_ocr.worker.configuracao import carregar_worker

    pesos, ancora = pesos_falsos(tmp_path)
    for nome, valor in [
        ("FUAD_OCR_WORKER_SEGREDO", "curto"),
        ("FUAD_OCR_GATEWAY_ENDERECO", "gateway.fuad"),
        ("FUAD_OCR_GATEWAY_ENDERECO", "0.0.0.0"),
        ("FUAD_OCR_WORKER_ESCUTA", "0.0.0.0:8100"),
        ("FUAD_OCR_PESOS_SHA256", "abc"),
        ("FUAD_OCR_VLLM_GPU_MEMORIA", "1.5"),
    ]:
        with pytest.raises(ErroDeConfiguracao) as erro:
            carregar_worker(ambiente_worker(pesos, ancora, **{nome: valor}))
        assert str(erro.value) == nome and valor not in str(erro.value).replace(nome, "")
