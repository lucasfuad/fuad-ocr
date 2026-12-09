"""PDF pequeno no `POST /v1/ocr`, rasterizado em memória e lido como a janela de imagens."""

from __future__ import annotations

import asyncio
import logging
import os
import tempfile
import threading
import time

import pypdfium2
import pypdfium2.raw as pdfium_c

from apoio_ocr import MODELO, PESOS_SHA256, TOKEN_PESQUISA, bearer, esperar, gateway, jpeg
from apoio_pdf import A4, MB, WorkerDoPdf, dimensoes_png, pdf_sintetico, pedido_pdf
from conftest import ambiente_base

MARCADOR = "MARCADOR-UNICO-0005-9d2e"
LIMITE_PDF = 20 * MB


def vigiar_escritas(monkeypatch, tmp_path) -> list[str]:
    """Registra toda abertura de arquivo para escrita e proíbe abrir PDF por caminho."""
    escritas: list[str] = []
    abrir = os.open

    def vigiar(caminho, flags, *args, **kwargs):
        if flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT):
            escritas.append(str(caminho))
        return abrir(caminho, flags, *args, **kwargs)

    def por_caminho(*args, **kwargs):
        raise AssertionError("o PDF não pode ser aberto por caminho no disco")

    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(os, "open", vigiar)
    monkeypatch.setattr(pdfium_c, "FPDF_LoadDocument", por_caminho)
    return escritas


def contar_renderizacoes(monkeypatch) -> list[int]:
    renderizacoes: list[int] = []
    original = pypdfium2.PdfPage.render

    def render(pagina, *args, **kwargs):
        renderizacoes.append(1)
        return original(pagina, *args, **kwargs)

    monkeypatch.setattr(pypdfium2.PdfPage, "render", render)
    return renderizacoes


def contar_aberturas(monkeypatch) -> list[int]:
    aberturas: list[int] = []
    original = pdfium_c.FPDF_LoadMemDocument64

    def carregar(*args, **kwargs):
        aberturas.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(pdfium_c, "FPDF_LoadMemDocument64", carregar)
    return aberturas


async def test_pdf_de_tres_paginas_devolve_tres_resultados(montar, monkeypatch, tmp_path):
    worker = WorkerDoPdf()
    usos: list = []
    interna, _, _ = gateway(montar, worker, usos=usos)
    dados = pdf_sintetico([(595, 842), (600, 842), (610, 842)], tamanho=1 * MB)
    escritas = vigiar_escritas(monkeypatch, tmp_path)
    resposta = await interna.post("/v1/ocr", headers=bearer(), **pedido_pdf(dados))
    assert resposta.status_code == 200
    corpo = resposta.json()
    assert corpo["contrato"] == "v1"
    assert corpo["modelo"] == {"nome": MODELO, "revisao": PESOS_SHA256[:32]}
    assert [p["numero"] for p in corpo["paginas"]] == [1, 2, 3]
    assert [p["estado"] for p in corpo["paginas"]] == ["ok", "ok", "ok"]
    # A ordem do arquivo aparece na largura de cada página rasterizada na escala 3.
    assert [p["texto"].split("largura ")[1].split()[0] for p in corpo["paginas"]] == ["1785", "1800", "1830"]
    for pagina in corpo["paginas"]:
        assert set(pagina) == {"numero", "estado", "texto", "linhas", "tempo_ms"}
    assert len(worker.chamadas) == 3
    assert all(dimensoes_png(c["imagem"])[1] == 2526 for c in worker.chamadas)
    assert len(usos) == 1 and usos[0].totais == {"ok": 3}
    assert escritas == []
    assert list(tmp_path.iterdir()) == []


async def test_pdf_no_limite_exato_e_aceito(montar):
    from fuad_ocr.configuracao import carregar

    config = carregar(ambiente_base())
    assert (config.pdf_max_paginas, config.pdf_max_bytes, config.pdf_escala) == (10, LIMITE_PDF, 3.0)
    worker = WorkerDoPdf()
    interna, _, _ = gateway(montar, worker)
    dados = pdf_sintetico(10, tamanho=LIMITE_PDF)
    assert len(dados) == LIMITE_PDF
    resposta = await interna.post("/v1/ocr", headers=bearer(), **pedido_pdf(dados))
    assert resposta.status_code == 200
    assert [p["numero"] for p in resposta.json()["paginas"]] == list(range(1, 11))
    assert {p["estado"] for p in resposta.json()["paginas"]} == {"ok"}


async def test_pdf_com_onze_paginas_e_recusado(montar, monkeypatch):
    worker = WorkerDoPdf()
    usos: list = []
    interna, _, _ = gateway(montar, worker, usos=usos)
    renderizacoes = contar_renderizacoes(monkeypatch)
    resposta = await interna.post("/v1/ocr", headers=bearer(), **pedido_pdf(pdf_sintetico(11, tamanho=2 * MB)))
    assert resposta.status_code == 413
    corpo = resposta.json()
    assert corpo["erro"] == "limite_paginas" and corpo["limite"] == 10
    assert corpo["correlacao"]
    assert renderizacoes == [] and worker.chamadas == [] and usos == []


async def test_pdf_acima_de_vinte_mb_e_recusado_antes_de_abrir(montar, monkeypatch):
    worker = WorkerDoPdf()
    interna, _, _ = gateway(montar, worker)
    aberturas = contar_aberturas(monkeypatch)
    resposta = await interna.post("/v1/ocr", headers=bearer(), **pedido_pdf(pdf_sintetico(3, tamanho=LIMITE_PDF + 1)))
    assert resposta.status_code == 413
    assert resposta.json()["erro"] == "limite_tamanho" and resposta.json()["limite"] == LIMITE_PDF
    assert aberturas == [] and worker.chamadas == []

    # Corpo acima do teto do pedido: a leitura para no teto, antes de separar as partes.
    teto = 21 * MB
    interna, _, _ = gateway(montar, worker, ambiente_base(FUAD_OCR_MAX_BYTES_PEDIDO=str(teto)))
    resposta = await interna.post("/v1/ocr", headers=bearer(), **pedido_pdf(pdf_sintetico(3, tamanho=22 * MB)))
    assert resposta.status_code == 413
    assert resposta.json()["erro"] == "limite_tamanho" and resposta.json()["limite"] == teto
    assert aberturas == []


async def test_pdf_protegido_por_senha_e_recusado(montar):
    worker = WorkerDoPdf()
    usos: list = []
    interna, _, _ = gateway(montar, worker, usos=usos)
    cifrado = pdf_sintetico(2, senha="segredo-sintetico", texto=MARCADOR)
    assert len(pypdfium2.PdfDocument(cifrado, password="segredo-sintetico")) == 2
    resposta = await interna.post("/v1/ocr", headers=bearer(), **pedido_pdf(cifrado))
    assert resposta.status_code == 400
    corpo = resposta.json()
    assert corpo["erro"] == "pdf_protegido"
    assert "Causa do PDFium:" in corpo["mensagem"] and "senha" in corpo["mensagem"]
    assert corpo["correlacao"]
    assert worker.chamadas == [] and usos == []


async def test_bytes_malformados_voltam_pdf_invalido(montar, caplog):
    worker = WorkerDoPdf()
    interna, _, _ = gateway(montar, worker)
    valido = pdf_sintetico(3, texto=MARCADOR)
    casos = [
        b"",
        f"lixo {MARCADOR}".encode(),
        valido[: len(valido) // 3],
        b"%PDF-1.7\n" + MARCADOR.encode() * 50,
        pdf_sintetico(0),
    ]
    with caplog.at_level(logging.DEBUG):
        for dados in casos:
            resposta = await interna.post("/v1/ocr", headers=bearer(), **pedido_pdf(dados))
            assert resposta.status_code == 400, dados[:20]
            corpo = resposta.json()
            assert corpo["erro"] == "pdf_invalido"
            assert "Causa do PDFium:" in corpo["mensagem"]
            assert MARCADOR not in resposta.text
    assert worker.chamadas == []
    assert not any(MARCADOR in registro.getMessage() for registro in caplog.records)


async def test_pagina_que_falha_nao_derruba_as_outras(montar, monkeypatch):
    worker = WorkerDoPdf()
    interna, _, _ = gateway(montar, worker)
    original = pypdfium2.PdfPage.render
    chamadas: list[int] = []

    def render(pagina, *args, **kwargs):
        chamadas.append(1)
        if len(chamadas) == 2:
            raise pypdfium2.PdfiumError("falha sintética de renderização")
        return original(pagina, *args, **kwargs)

    monkeypatch.setattr(pypdfium2.PdfPage, "render", render)
    resposta = await interna.post("/v1/ocr", headers=bearer(), **pedido_pdf(pdf_sintetico(3)))
    assert resposta.status_code == 200
    paginas = resposta.json()["paginas"]
    assert [p["estado"] for p in paginas] == ["ok", "erro", "ok"]
    assert paginas[1]["causa"] == "imagem_invalida"
    assert len(worker.chamadas) == 2


async def test_nada_do_pdf_vai_a_disco_nem_a_log(montar, monkeypatch, tmp_path, caplog):
    worker = WorkerDoPdf()
    interna, _, _ = gateway(montar, worker)
    dados = pdf_sintetico(5, texto=MARCADOR)
    escritas = vigiar_escritas(monkeypatch, tmp_path)
    with caplog.at_level(logging.DEBUG):
        resposta = await interna.post("/v1/ocr", headers=bearer(), **pedido_pdf(dados))
    assert resposta.status_code == 200
    assert [p["estado"] for p in resposta.json()["paginas"]] == ["ok"] * 5
    assert not any(MARCADOR in registro.getMessage() for registro in caplog.records)
    assert escritas == []
    assert list(tmp_path.iterdir()) == []


async def test_pdf_em_multipart_com_metadados(montar):
    worker = WorkerDoPdf()
    usos: list = []
    interna, _, _ = gateway(montar, worker, usos=usos)
    resposta = await interna.post(
        "/v1/ocr", headers=bearer(TOKEN_PESQUISA), **pedido_pdf(pdf_sintetico(3), escritorio="0190f0c2-0000-7000-8000-0000000000f0")
    )
    assert resposta.status_code == 200
    assert [p["numero"] for p in resposta.json()["paginas"]] == [1, 2, 3]
    assert (usos[0].consumidor, usos[0].escritorio, usos[0].totais) == ("pesquisa", "0190f0c2-0000-7000-8000-0000000000f0", {"ok": 3})

    sem_escritorio = await interna.post("/v1/ocr", headers=bearer(), **pedido_pdf(pdf_sintetico(1), escritorio=None))
    assert sem_escritorio.status_code == 400
    assert (sem_escritorio.json()["erro"], sem_escritorio.json()["campo"]) == ("pedido_invalido", "escritorio")


async def test_pdf_e_imagens_no_mesmo_pedido_sao_recusados(montar, monkeypatch):
    worker = WorkerDoPdf()
    interna, _, _ = gateway(montar, worker)
    aberturas = contar_aberturas(monkeypatch)
    dados = pdf_sintetico(2)
    casos = [
        (pedido_pdf(dados, extras=[("pagina-1", ("pagina-1", jpeg(rotulo="a"), "image/jpeg"))]), "pdf"),
        (pedido_pdf(dados, extras=[("pdf", ("outro.pdf", dados, "application/pdf"))]), "pdf"),
        (pedido_pdf(dados, tipo="application/octet-stream"), "pdf"),
        (pedido_pdf(dados, metadados={"escritorio": "0190f0c2-0000-7000-8000-00000000e5c0", "paginas": [1, 2]}), "paginas"),
    ]
    for argumentos, campo in casos:
        resposta = await interna.post("/v1/ocr", headers=bearer(), **argumentos)
        assert resposta.status_code == 400
        assert (resposta.json()["erro"], resposta.json()["campo"]) == ("pedido_invalido", campo)
    assert aberturas == [] and worker.chamadas == []


async def test_parte_do_pdf_nao_vai_para_arquivo_temporario(montar, monkeypatch, tmp_path):
    import starlette.formparsers

    def proibido(*args, **kwargs):
        raise AssertionError("request.form() não pode ser usado: grava parte em arquivo temporário")

    worker = WorkerDoPdf()
    interna, _, _ = gateway(montar, worker)
    dados = pdf_sintetico(10, tamanho=19 * MB)
    monkeypatch.setattr(starlette.formparsers.MultiPartParser, "__init__", proibido)
    escritas = vigiar_escritas(monkeypatch, tmp_path)
    resposta = await interna.post("/v1/ocr", headers=bearer(), **pedido_pdf(dados))
    assert resposta.status_code == 200
    assert len(resposta.json()["paginas"]) == 10
    assert escritas == []
    assert list(tmp_path.iterdir()) == []


async def test_dois_pdfs_ao_mesmo_tempo_nao_chamam_o_pdfium_em_paralelo(montar, monkeypatch):
    estado = {"em_voo": 0, "pico": 0, "chamadas": 0}
    trava = threading.Lock()
    nomes = [
        "FPDF_LoadMemDocument64",
        "FPDF_GetPageCount",
        "FPDF_LoadPage",
        "FPDF_GetPageWidthF",
        "FPDF_GetPageHeightF",
        "FPDF_RenderPageBitmap",
        "FPDF_ClosePage",
        "FPDFBitmap_Destroy",
        "FPDF_CloseDocument",
    ]

    def vigiada(original, atraso):
        def chamar(*args, **kwargs):
            with trava:
                estado["em_voo"] += 1
                estado["chamadas"] += 1
                estado["pico"] = max(estado["pico"], estado["em_voo"])
            try:
                time.sleep(atraso)
                return original(*args, **kwargs)
            finally:
                with trava:
                    estado["em_voo"] -= 1

        return chamar

    for nome in nomes:
        atraso = 0.02 if nome == "FPDF_RenderPageBitmap" else 0.001
        monkeypatch.setattr(pdfium_c, nome, vigiada(getattr(pdfium_c, nome), atraso))

    worker = WorkerDoPdf()
    usos: list = []
    interna, _, _ = gateway(montar, worker, usos=usos)
    respostas = await asyncio.gather(
        interna.post("/v1/ocr", headers=bearer(), **pedido_pdf(pdf_sintetico(3))),
        interna.post("/v1/ocr", headers=bearer(TOKEN_PESQUISA), **pedido_pdf(pdf_sintetico(3))),
    )
    assert [r.status_code for r in respostas] == [200, 200]
    assert all([p["estado"] for p in r.json()["paginas"]] == ["ok"] * 3 for r in respostas)
    assert {u.consumidor for u in usos} == {"indexador", "pesquisa"}
    assert estado["chamadas"] > 20
    assert estado["pico"] == 1


async def test_prazo_esgotado_no_meio_da_rasterizacao(montar, monkeypatch):
    from fuad_ocr.pdf import TRAVA_DO_PDFIUM

    original = pypdfium2.PdfPage.render
    renderizacoes: list[int] = []

    def lento(pagina, *args, **kwargs):
        renderizacoes.append(1)
        time.sleep(0.4)
        return original(pagina, *args, **kwargs)

    monkeypatch.setattr(pypdfium2.PdfPage, "render", lento)
    ambiente = ambiente_base(FUAD_OCR_PRAZO_PEDIDO_S="1", FUAD_OCR_WORKER_TIMEOUT_CONEXAO_S="0.1")
    worker = WorkerDoPdf()
    interna, _, _ = gateway(montar, worker, ambiente)
    dados = pdf_sintetico(5)
    inicio = time.monotonic()
    resposta = await interna.post("/v1/ocr", headers=bearer(), **pedido_pdf(dados))
    decorrido = time.monotonic() - inicio
    assert resposta.status_code == 200
    assert decorrido < 1.0
    paginas = resposta.json()["paginas"]
    assert [p["numero"] for p in paginas] == [1, 2, 3, 4, 5]
    assert paginas[0]["estado"] == "ok"
    assert paginas[-1]["estado"] == "erro" and paginas[-1]["causa"] == "prazo_esgotado"
    assert all(p["causa"] == "prazo_esgotado" for p in paginas if p["estado"] == "erro")
    await esperar(lambda: not TRAVA_DO_PDFIUM.locked(), limite_s=3.0)
    assert len(renderizacoes) <= 3


async def test_pdf_tambem_pela_entrada_publica_com_token_da_pessoa(montar, painel):
    painel.emitir("token-da-pessoa-pdf", contaId="escritorio-da-pessoa")
    worker = WorkerDoPdf()
    usos: list = []
    _, publica, _ = gateway(montar, worker, usos=usos)
    resposta = await publica.post(
        "/v1/ocr",
        headers={"Authorization": "Bearer token-da-pessoa-pdf"},
        **pedido_pdf(pdf_sintetico([A4, A4]), escritorio=None),
    )
    assert resposta.status_code == 200
    assert [p["estado"] for p in resposta.json()["paginas"]] == ["ok", "ok"]
    assert (usos[0].consumidor, usos[0].escritorio) == ("app-desktop", "escritorio-da-pessoa")


async def test_pagina_lida_sai_da_memoria_antes_do_fim_do_pedido(montar):
    import gc

    from fuad_ocr.janela import PaginaRecebida

    worker = WorkerDoPdf({"1830": {"segurar": True}})
    interna, _, _ = gateway(montar, worker)
    dados = pdf_sintetico([(595, 842), (600, 842), (610, 842)], tamanho=1 * MB)
    pedido = asyncio.create_task(interna.post("/v1/ocr", headers=bearer(), **pedido_pdf(dados)))
    await esperar(lambda: len(worker.chamadas) == 3 and worker.em_voo == 1)
    gc.collect()
    vivas = [o for o in gc.get_objects() if isinstance(o, PaginaRecebida)]
    assert len(vivas) <= 1
    worker.liberar.set()
    resposta = await pedido
    assert [p["estado"] for p in resposta.json()["paginas"]] == ["ok", "ok", "ok"]
