"""Janela válida, resultado por página, régua de texto útil e conteúdo só em memória."""

from __future__ import annotations

import logging
import os
import tempfile

from hypothesis import given, settings
from hypothesis import strategies as st

from apoio_ocr import (
    MODELO,
    PESOS_SHA256,
    TEXTO_UTIL,
    WorkerFalso,
    bearer,
    gateway,
    janela,
    jpeg,
    jpeg_corrompido,
    png,
    webp,
)
from conftest import ambiente_base

MARCADOR = "MARCADOR-UNICO-0003-c41f"


async def test_janela_valida_devolve_um_resultado_por_pagina(montar):
    worker = WorkerFalso()
    usos: list = []
    interna, _, _ = gateway(montar, worker, usos=usos)
    resposta = await interna.post(
        "/v1/ocr",
        headers=bearer(),
        **janela([(12, jpeg(rotulo="p12")), (13, png(rotulo="p13"), "image/png"), (14, webp(rotulo="p14"), "image/webp")]),
    )
    assert resposta.status_code == 200
    corpo = resposta.json()
    assert corpo["contrato"] == "v1"
    assert corpo["modelo"] == {"nome": MODELO, "revisao": PESOS_SHA256[:32]}
    assert [p["numero"] for p in corpo["paginas"]] == [12, 13, 14]
    for pagina in corpo["paginas"]:
        assert pagina["estado"] == "ok"
        assert pagina["texto"] == TEXTO_UTIL
        assert pagina["linhas"] == []
        assert isinstance(pagina["tempo_ms"], int)
    assert isinstance(corpo["tempo_ms"], int)
    assert len(worker.chamadas) == 3
    assert {c["caminho"] for c in worker.chamadas} == {"/v1/pagina"}
    segredo = ambiente_base()["FUAD_OCR_WORKER_SEGREDO"]
    assert {c["autorizacao"] for c in worker.chamadas} == {f"Bearer {segredo}"}
    assert len(usos) == 1
    assert (usos[0].consumidor, usos[0].escritorio, usos[0].totais) == ("indexador", "0190f0c2-0000-7000-8000-00000000e5c0", {"ok": 3})


async def test_pagina_em_branco_volta_sem_texto_util(montar):
    worker = WorkerFalso({"branca": {"texto": "  \n 12 \n"}})
    interna, _, _ = gateway(montar, worker)
    resposta = await interna.post(
        "/v1/ocr", headers=bearer(), **janela([(1, jpeg(rotulo="a")), (2, jpeg(rotulo="branca")), (3, jpeg(rotulo="b"))])
    )
    assert resposta.status_code == 200
    paginas = resposta.json()["paginas"]
    assert [p["estado"] for p in paginas] == ["ok", "sem_texto_util", "ok"]
    assert paginas[1]["texto"] == "" and paginas[1]["linhas"] == []


@settings(max_examples=200, deadline=None)
@given(letras=st.integers(0, 300), controles=st.integers(0, 6), espacos=st.integers(0, 50))
def test_regua_de_texto_util_igual_a_do_cliente(letras, controles, espacos):
    from fuad_ocr.resultado import texto_util

    texto = "á" * letras + " " * espacos + "\x01" * controles + "\n\t\r"
    comprimento = letras + espacos + controles + 3
    esperado = letras >= 100 and controles / comprimento < 0.01
    assert texto_util(texto) is esperado
    assert texto_util("�" * 2 + "a" * 150) is False
    assert texto_util("a" * 99) is False and texto_util("a" * 100) is True


async def test_imagem_invalida_falha_so_na_propria_pagina(montar):
    worker = WorkerFalso()
    interna, _, _ = gateway(montar, worker)
    resposta = await interna.post(
        "/v1/ocr",
        headers=bearer(),
        **janela([(1, jpeg(rotulo="a")), (2, jpeg_corrompido("b")), (3, png(rotulo="c"), "image/jpeg")]),
    )
    assert resposta.status_code == 200
    paginas = resposta.json()["paginas"]
    assert [p["estado"] for p in paginas] == ["ok", "erro", "erro"]
    assert paginas[1]["causa"] == "imagem_invalida" and paginas[2]["causa"] == "imagem_invalida"
    assert len(worker.chamadas) == 1


@settings(max_examples=300, deadline=None)
@given(tipo=st.sampled_from(["image/jpeg", "image/png", "image/webp"]), dados=st.binary(max_size=200))
def test_cabecalho_de_imagem_arbitrario_nunca_derruba(tipo, dados):
    from fuad_ocr.imagens import verificar_imagem

    assert verificar_imagem(tipo, dados, max_pixels=16_000_000, max_lado=16_384) in (
        None,
        "imagem_invalida",
        "imagem_grande_demais",
    )


async def test_nenhum_conteudo_de_pagina_sai_da_memoria(montar, caplog, tmp_path, monkeypatch):
    escritas: list[str] = []
    abrir = os.open

    def vigiar(caminho, flags, *args, **kwargs):
        if flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT):
            escritas.append(str(caminho))
        return abrir(caminho, flags, *args, **kwargs)

    worker = WorkerFalso({"marcada": {"texto": f"{TEXTO_UTIL} {MARCADOR}"}})
    interna, _, _ = gateway(montar, worker)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(os, "open", vigiar)
    with caplog.at_level(logging.DEBUG):
        resposta = await interna.post(
            "/v1/ocr", headers=bearer(), **janela([(1, jpeg(rotulo=f"marcada {MARCADOR}")), (2, jpeg(rotulo="b"))])
        )
    assert resposta.status_code == 200
    assert MARCADOR in resposta.json()["paginas"][0]["texto"]
    assert not any(MARCADOR in registro.getMessage() for registro in caplog.records)
    assert escritas == []
    assert list(tmp_path.iterdir()) == []


async def test_resposta_encaixa_no_pagina_ocr_local(montar):
    from fuad_ocr.cliente_referencia import para_paginas_ocr_local

    worker = WorkerFalso({"branca": {"texto": ""}})
    interna, _, _ = gateway(montar, worker)
    resposta = await interna.post(
        "/v1/ocr",
        headers=bearer(),
        **janela([(1, jpeg(rotulo="a")), (2, jpeg(rotulo="branca")), (3, jpeg_corrompido())]),
    )
    convertidas = para_paginas_ocr_local(resposta.json())
    assert convertidas[0] == {"texto": TEXTO_UTIL, "revisao": PESOS_SHA256[:32], "linhas": []}
    assert len(convertidas[0]["revisao"]) <= 32
    assert convertidas[1] is None and convertidas[2] is None


async def test_janela_em_multipart_sem_arquivo_temporario(montar, tmp_path, monkeypatch):
    import starlette.formparsers

    def proibido(*args, **kwargs):
        raise AssertionError("request.form() não pode ser usado: grava parte em arquivo temporário")

    escritas: list[str] = []
    abrir = os.open

    def vigiar(caminho, flags, *args, **kwargs):
        if flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT):
            escritas.append(str(caminho))
        return abrir(caminho, flags, *args, **kwargs)

    worker = WorkerFalso()
    interna, _, _ = gateway(montar, worker)
    monkeypatch.setattr(starlette.formparsers.MultiPartParser, "__init__", proibido)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(os, "open", vigiar)
    grande = b"\x00" * (2 * 1024 * 1024)
    resposta = await interna.post(
        "/v1/ocr",
        headers=bearer(),
        **janela(
            [(3, jpeg(rotulo="p3") + grande), (1, jpeg(rotulo="p1") + grande), (2, jpeg(rotulo="p2") + grande)],
            numeros=[1, 2, 3],
        ),
    )
    assert resposta.status_code == 200
    assert [p["numero"] for p in resposta.json()["paginas"]] == [1, 2, 3]
    assert escritas == []
    assert list(tmp_path.iterdir()) == []


async def test_imagem_acima_do_limite_de_pixels_falha_so_na_propria_pagina(montar):
    from fuad_ocr.configuracao import carregar

    assert carregar(ambiente_base()).max_pixels_imagem == 16_000_000
    assert carregar(ambiente_base()).max_lado_imagem == 16_384
    paginas = [(1, jpeg(1000, 1400, "a")), (2, jpeg(5000, 4000, "b")), (3, png(20000, 100, "c"), "image/png")]

    worker = WorkerFalso()
    interna, _, _ = gateway(montar, worker)
    resposta = await interna.post("/v1/ocr", headers=bearer(), **janela(paginas))
    assert resposta.status_code == 200
    corpo = resposta.json()["paginas"]
    assert [p["estado"] for p in corpo] == ["ok", "erro", "erro"]
    assert corpo[1]["causa"] == corpo[2]["causa"] == "imagem_grande_demais"
    assert len(worker.chamadas) == 1

    worker = WorkerFalso()
    interna, _, _ = gateway(montar, worker, ambiente_base(FUAD_OCR_MAX_PIXELS_IMAGEM="25000000"))
    resposta = await interna.post("/v1/ocr", headers=bearer(), **janela(paginas))
    assert [p["estado"] for p in resposta.json()["paginas"]] == ["ok", "ok", "erro"]
