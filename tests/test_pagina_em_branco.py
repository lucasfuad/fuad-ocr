"""Página em branco volta `sem_texto_util` sem ir ao modelo.

O adaptador do worker é o real, com o vLLM e o detector falsos; o gateway, quando entra,
é o real e chama o adaptador pelo ASGI, com a origem do gateway.
"""

from __future__ import annotations

import httpx
import pytest

from apoio_branco import branca, branca_com_transparencia, paragrafo, paragrafo_cinza, paragrafo_em_fundo_transparente, paragrafo_16_bits, toda_transparente, quase_branca, texto_claro_em_fundo_escuro, uma_linha_curta
from apoio_ocr import bearer, janela
from apoio_worker import GATEWAY, DetectorFalso, VllmFalso, ambiente_worker, montar_adaptador, pagina, pesos_falsos


class WorkerReal:
    """O adaptador real atrás do `ClienteWorker` do gateway, pela origem liberada."""

    def __init__(self, app):
        self.app = app

    def transporte(self) -> httpx.AsyncBaseTransport:
        return httpx.ASGITransport(app=self.app, client=(GATEWAY, 41234))


async def ler_no_worker(tmp_path, imagens: list[bytes], **ambiente: str):
    pesos, ancora = pesos_falsos(tmp_path)
    vllm, detector = VllmFalso(), DetectorFalso()
    cliente, _, _ = montar_adaptador(ambiente_worker(pesos, ancora, **ambiente), vllm, detector)
    respostas = []
    for dados in imagens:
        corpo, cabecalhos = pagina(dados, tipo="image/jpeg" if dados[:2] == b"\xff\xd8" else "image/png")
        respostas.append(await cliente.post("/v1/pagina", content=corpo, headers=cabecalhos))
    return respostas, vllm, detector


async def test_pagina_em_branco_volta_sem_texto_sem_ir_ao_modelo(tmp_path):
    [resposta], vllm, detector = await ler_no_worker(tmp_path, [branca()])
    assert resposta.status_code == 200
    dados = resposta.json()
    assert dados["texto"] == "" and dados["linhas"] == []
    assert dados["modelo"] and dados["pesos_sha256"]
    assert vllm.pedidos == [] and detector.chamadas == 0


async def test_janela_com_pagina_em_branco_no_gateway(tmp_path, montar):
    from apoio_ocr import gateway

    pesos, ancora = pesos_falsos(tmp_path)
    vllm = VllmFalso()
    _, app, _ = montar_adaptador(ambiente_worker(pesos, ancora), vllm, DetectorFalso())
    usos: list = []
    interna, _, _ = gateway(montar, WorkerReal(app), usos=usos)
    resposta = await interna.post(
        "/v1/ocr", headers=bearer(), **janela([(1, paragrafo(), "image/png"), (2, branca(), "image/png")])
    )
    assert resposta.status_code == 200
    paginas = resposta.json()["paginas"]
    assert [p["estado"] for p in paginas] == ["ok", "sem_texto_util"]
    assert not paginas[1]["texto"] and paginas[1]["linhas"] == []
    assert len(vllm.pedidos) == 1
    assert usos[0].totais == {"ok": 1, "sem_texto_util": 1}


async def test_conferencia_de_branco_pode_ser_desligada(tmp_path):
    [resposta], vllm, _ = await ler_no_worker(tmp_path, [branca()], FUAD_OCR_BRANCO_LIGADO="0")
    assert resposta.status_code == 200 and len(vllm.pedidos) == 1
    from fuad_ocr.configuracao import ErroDeConfiguracao
    from fuad_ocr.worker.configuracao import carregar_worker

    pesos, ancora = pesos_falsos(tmp_path / "outro")
    with pytest.raises(ErroDeConfiguracao) as erro:
        carregar_worker(ambiente_worker(pesos, ancora, FUAD_OCR_BRANCO_LIGADO="talvez"))
    assert str(erro.value) == "FUAD_OCR_BRANCO_LIGADO"


@pytest.mark.parametrize("formato", ["PNG", "JPEG"])
async def test_pagina_quase_branca_com_ruido_de_escaneamento(tmp_path, formato):
    respostas, vllm, detector = await ler_no_worker(tmp_path, [quase_branca(formato), quase_branca(formato, semente=11)])
    assert [r.json()["texto"] for r in respostas] == ["", ""]
    assert vllm.pedidos == [] and detector.chamadas == 0


def test_regua_de_branco_sobre_as_paginas_sinteticas():
    from fuad_ocr.worker.pagina_em_branco import em_branco

    assert em_branco(branca()) and em_branco(branca("JPEG"))
    assert em_branco(quase_branca()) and em_branco(quase_branca("JPEG"))
    for com_texto in (uma_linha_curta(), paragrafo(), texto_claro_em_fundo_escuro()):
        assert not em_branco(com_texto)


def test_imagem_que_nao_decodifica_vai_ao_modelo():
    from apoio_ocr import png
    from fuad_ocr.worker.pagina_em_branco import em_branco

    assert not em_branco(png(1000, 1400, "so-cabecalho"))
    assert not em_branco(b"")


async def test_pagina_com_pouco_texto_real_continua_indo_ao_modelo(tmp_path):
    respostas, vllm, detector = await ler_no_worker(
        tmp_path, [uma_linha_curta(), paragrafo(), texto_claro_em_fundo_escuro()]
    )
    assert all(r.status_code == 200 and r.json()["texto"] for r in respostas)
    assert len(vllm.pedidos) == 3 and detector.chamadas == 3


@pytest.mark.parametrize("tom", [200, 215, 225, 235, 240])
def test_texto_de_baixo_contraste_nao_e_branco(tom):
    from fuad_ocr.worker.pagina_em_branco import em_branco

    assert not em_branco(paragrafo_cinza(tom))


async def test_paragrafo_cinza_vai_ao_modelo(tmp_path):
    respostas, vllm, detector = await ler_no_worker(tmp_path, [paragrafo_cinza(200), paragrafo_cinza(225)])
    assert all(r.json()["texto"] for r in respostas)
    assert len(vllm.pedidos) == 2 and detector.chamadas == 2


def test_imagem_com_transparencia_vai_ao_modelo():
    from fuad_ocr.worker.pagina_em_branco import em_branco

    assert not em_branco(paragrafo_em_fundo_transparente())
    # Toda transparente: o fundo que o modelo vê é incerto, então ela também vai a ele.
    assert not em_branco(toda_transparente())
    # Alfa todo opaco (canvas renderizado) não muda a régua: a página branca continua branca.
    assert em_branco(branca_com_transparencia())


async def test_paragrafo_em_fundo_transparente_e_lido_pelo_modelo(tmp_path):
    [resposta], vllm, detector = await ler_no_worker(tmp_path, [paragrafo_em_fundo_transparente()])
    assert resposta.json()["texto"] and len(vllm.pedidos) == 1 and detector.chamadas == 1


def test_png_de_16_bits_vai_ao_modelo():
    import io

    from PIL import Image

    from fuad_ocr.worker.pagina_em_branco import em_branco

    dados = paragrafo_16_bits()
    assert Image.open(io.BytesIO(dados)).mode.startswith("I")
    assert not em_branco(dados)
