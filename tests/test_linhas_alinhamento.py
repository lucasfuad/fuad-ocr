"""Lógica pura do lado do worker (recorte, confiança, caixa, alinhamento e detector).

Entradas sintéticas: páginas desenhadas com gabarito em `tests/apoio_linhas.py`,
tokens em pedaços de bytes e detectores falsos. Nada aqui usa GPU nem modelo.
"""

from __future__ import annotations

import asyncio
import math
import subprocess
import sys
import time

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from apoio_linhas import (
    LinhaDesenhada,
    amostra_sintetica,
    comprimento_js,
    fatia_js,
    iou,
    linhas_do_worker,
    pagina_sintetica,
)


def test_confianca_e_a_media_das_probabilidades_dos_tokens():
    from fuad_ocr.alinhamento import Token, confianca, confiancas_por_linha, segmentar

    logprobs = [math.log(0.9), math.log(0.8), math.log(1.0), math.log(0.5)]
    assert confianca(logprobs) == pytest.approx(0.8)
    assert confianca([]) is None

    # Os 4 tokens que tocam a linha "ação" cortam o "ç" e o "ã" no meio dos bytes; a linha
    # vizinha tem outro logprob, que não pode entrar na média.
    texto = "# ação\nvizinha"
    brutos = texto.encode("utf-8")
    cortes = [(0, 3, 0.9), (3, 4, 0.8), (4, 6, 1.0), (6, 9, 0.5), (9, len(brutos), 0.1)]
    tokens = [Token(brutos[a:b], math.log(p)) for a, b, p in cortes]
    linhas = segmentar(texto)
    assert [texto[l.ini : l.fim] for l in linhas] == ["ação", "vizinha"]
    assert confiancas_por_linha(texto, tokens, linhas) == [pytest.approx(0.8), pytest.approx(0.1)]


def test_confianca_sem_logprobs_deixa_a_pagina_sem_linhas():
    from fuad_ocr.alinhamento import Token, confiancas_por_linha, montar_linhas, segmentar

    texto = "Linha um\nLinha dois"
    linhas = segmentar(texto)
    assert confiancas_por_linha(texto, [], linhas) is None
    assert confiancas_por_linha(texto, [Token(b"outro texto", -0.1)], linhas) is None  # não reconstitui
    assert montar_linhas(texto, None, None, 1000, 1400) == []
    # Texto com espaços tirados nas pontas ainda é localizado nos bytes dos tokens.
    tokens = [Token(b"  Linha um\nLinha", -0.2), Token(b" dois\n", -0.4)]
    assert len(confiancas_por_linha(texto, tokens, linhas)) == 2


def test_tabela_em_markdown_nunca_recebe_a_caixa_de_outra_linha():
    from fuad_ocr.alinhamento import segmentar

    celulas = [
        [(80, 160, 136, 188), (500, 160, 570, 188)],
        [(80, 204, 290, 232), (500, 204, 640, 232)],
        [(80, 248, 374, 276), (500, 248, 640, 276)],
    ]
    linhas = [
        LinhaDesenhada("Quadro de custas do processo", "Quadro de custas do processo", 80, 100),
        LinhaDesenhada("| Item | Valor |", "Item | Valor", caixas_px=celulas[0]),
        LinhaDesenhada("| --- | --- |"),
        LinhaDesenhada("| Custas iniciais | R$ 120,00 |", "Custas iniciais | R$ 120,00", caixas_px=celulas[1]),
        LinhaDesenhada("| Diligência do oficial | R$ 45,50 |", "Diligência do oficial | R$ 45,50", caixas_px=celulas[2]),
        LinhaDesenhada("Total das custas apuradas pela contadoria", "Total das custas apuradas pela contadoria", 80, 300),
    ]
    pagina = pagina_sintetica(linhas)
    segmentos = segmentar(pagina.texto)
    assert [s.tabela for s in segmentos] == [False, True, True, True, False]
    resultado = asyncio.run(linhas_do_worker(pagina))
    assert [pagina.texto[l["ini"] : l["fim"]] for l in resultado.linhas] == pagina.conteudos
    tabela = resultado.linhas[1:4]
    assert all(l["caixa"] is None for l in tabela)  # default seguro
    for indice in (0, 4):
        assert iou(resultado.linhas[indice]["caixa"], pagina.gabarito[indice]) >= 0.5


_LINHA = st.tuples(
    st.sampled_from(["", "# ", "## ", "- ", "* ", "> ", "| ", "1. ", "   "]),
    st.text(st.sampled_from(list("abc çãé§|*-#") + ["𝔄", "😀"]), max_size=30),
)
_CAIXA = st.tuples(
    st.integers(0, 990), st.integers(0, 1390), st.integers(1, 1200), st.integers(1, 200)
).map(lambda c: [(c[0], c[1]), (c[0] + c[2], c[1]), (c[0] + c[2], c[1] + c[3]), (c[0], c[1] + c[3])])


@settings(max_examples=150, deadline=None)
@given(linhas=st.lists(_LINHA, max_size=15), poligonos=st.lists(_CAIXA, max_size=20), lp=st.floats(-30, 0))
def test_linhas_em_ordem_e_sem_sobreposicao(linhas, poligonos, lp):
    from fuad_ocr.alinhamento import Token, montar_linhas
    from fuad_ocr.linhas import linhas_da_pagina

    texto = "\n".join(prefixo + corpo for prefixo, corpo in linhas)
    brutos = texto.encode("utf-8")
    tokens = [Token(brutos[i : i + 2], lp) for i in range(0, len(brutos), 2)]
    produzidas = montar_linhas(texto, tokens, poligonos, 1000, 1400)
    for conjunto, comprimento in ((produzidas, len(texto)), (linhas_da_pagina(texto, produzidas), comprimento_js(texto))):
        fim_anterior = 0
        for linha in conjunto:
            assert set(linha) == {"ini", "fim", "caixa", "confianca"}
            assert fim_anterior <= linha["ini"] < linha["fim"] <= comprimento
            assert 0 <= linha["confianca"] <= 1
            if linha["caixa"] is not None:
                x, y, w, h = linha["caixa"]
                assert all(0 <= v <= 1 for v in linha["caixa"]) and x + w <= 1 and y + h <= 1
            fim_anterior = linha["fim"]
    assert len(linhas_da_pagina(texto, produzidas)) == len(produzidas)


def test_detector_em_paralelo_nao_soma_tempo_a_pagina():
    from fuad_ocr.alinhamento import ConfigDetector

    pagina = pagina_sintetica([LinhaDesenhada("Linha do termo de audiência", "Linha do termo de audiência", 80, 100)])

    async def gerar():
        await asyncio.sleep(0.1)  # a GPU gerando o texto
        return pagina.texto, pagina.tokens

    async def detectar():
        await asyncio.sleep(0.08)  # a CPU detectando as linhas
        return pagina.poligonos

    async def janela(config):
        inicio = time.monotonic()
        resultados = [await linhas_do_worker(pagina, gerar=gerar, detectar=detectar, config=config) for _ in range(10)]
        return time.monotonic() - inicio, resultados

    sem, _ = asyncio.run(janela(ConfigDetector(ligado=False)))
    com, resultados = asyncio.run(janela(ConfigDetector()))
    assert (com - sem) / 10 < 0.03  # tempo adicional por página: o detector corre junto da geração
    assert all(r.linhas[0]["caixa"] is not None for r in resultados)


def test_detector_nao_ocupa_a_gpu():
    from fuad_ocr.alinhamento import DISPOSITIVO_DO_DETECTOR, ConfigDetector, configuracao_do_detector
    from fuad_ocr.configuracao import ErroDeConfiguracao

    codigo = (
        "import sys, fuad_ocr.alinhamento, fuad_ocr.linhas;"
        "pesadas = {'torch', 'vllm', 'paddle', 'paddleocr', 'pynvml', 'cuda'} & set(sys.modules);"
        "sys.exit(1 if pesadas else 0)"
    )
    assert subprocess.run([sys.executable, "-c", codigo], capture_output=True).returncode == 0
    assert DISPOSITIVO_DO_DETECTOR == "cpu"
    padrao = configuracao_do_detector({})
    assert (padrao.ligado, padrao.teto_s, padrao.dispositivo) == (True, 5.0, "cpu")
    assert configuracao_do_detector({"FUAD_OCR_DETECTOR_LIGADO": "0", "FUAD_OCR_DETECTOR_TETO_MS": "250"}) == ConfigDetector(
        ligado=False, teto_s=0.25
    )
    for nome, valor in (("FUAD_OCR_DETECTOR_LIGADO", "talvez"), ("FUAD_OCR_DETECTOR_TETO_MS", "0"), ("FUAD_OCR_DETECTOR_TETO_MS", "abc")):
        with pytest.raises(ErroDeConfiguracao) as erro:
            configuracao_do_detector({nome: valor})
        assert str(erro.value) == nome


def test_qualidade_do_alinhamento_na_amostra_sintetica():
    from fuad_ocr.alinhamento import montar_linhas

    total = corretas = trocadas = 0
    for pagina in amostra_sintetica():
        linhas = montar_linhas(pagina.texto, pagina.tokens, pagina.poligonos, pagina.largura, pagina.altura)
        assert [pagina.texto[l["ini"] : l["fim"]] for l in linhas] == pagina.conteudos
        for linha, gabarito in zip(linhas, pagina.gabarito):
            total += 1
            if linha["caixa"] is None:
                continue
            if iou(linha["caixa"], gabarito) >= 0.5:
                corretas += 1
            else:
                trocadas += 1
    assert trocadas == 0
    # Piso do simulador (10% das linhas faltam no detector), não o alvo do ensaio (FIND-PROD-002).
    assert corretas / total >= 0.7


def test_duas_colunas_nao_trocam_caixas():
    from fuad_ocr.alinhamento import montar_linhas

    esquerda = ["Vistos e examinados", "estes autos de ação", "de cobrança movida", "pela parte autora", "contra o réu citado", "em seu domicílio"]
    direita = ["Decido que a prova", "documental basta", "para o julgamento", "antecipado do mérito", "nos termos legais", "e julgo procedente"]
    linhas = [LinhaDesenhada("# Sentença da primeira vara cível da comarca", "Sentença da primeira vara cível da comarca", 80, 40)]
    linhas += [LinhaDesenhada(c, c, 80, 100 + 44 * i) for i, c in enumerate(esquerda)]
    linhas += [LinhaDesenhada(c, c, 540, 100 + 44 * i) for i, c in enumerate(direita)]
    pagina = pagina_sintetica(linhas)
    produzidas = montar_linhas(pagina.texto, pagina.tokens, pagina.poligonos, pagina.largura, pagina.altura)
    assert len(produzidas) == 13
    com_caixa = [(l, g) for l, g in zip(produzidas, pagina.gabarito) if l["caixa"] is not None]
    assert all(iou(l["caixa"], g) >= 0.5 for l, g in com_caixa)  # nenhuma caixa de outra linha
    assert len(com_caixa) >= 11


@pytest.mark.parametrize(
    ("linha", "recorte"),
    [
        ("# Sentença", "Sentença"),
        ("- Item da lista", "Item da lista"),
        ("### Relatório", "Relatório"),
        ("* outro item", "outro item"),
        ("> citação do acórdão", "citação do acórdão"),
        ("1. Considerando o pedido", "1. Considerando o pedido"),
        ("**Dispositivo** final", "**Dispositivo** final"),
        ("  - item recuado  ", "item recuado"),
    ],
)
def test_marcacao_de_bloco_fica_fora_do_intervalo(linha, recorte):
    from fuad_ocr.alinhamento import Token, montar_linhas
    from fuad_ocr.linhas import linhas_da_pagina

    texto = f"Termo 𝔄\n{linha}\n\n---\n"
    tokens = [Token(texto.encode("utf-8"), -0.1)]
    [_, convertida] = linhas_da_pagina(texto, montar_linhas(texto, tokens, None, 1000, 1400))
    assert fatia_js(texto, convertida["ini"], convertida["fim"]) == recorte


def test_tabela_sem_barras_nas_pontas_tambem_fica_sem_caixa():
    from fuad_ocr.alinhamento import segmentar

    celulas = [
        [(80, 160, 136, 188), (500, 160, 570, 188)],
        [(80, 204, 290, 232), (500, 204, 640, 232)],
        [(80, 248, 374, 276), (500, 248, 640, 276)],
    ]
    linhas = [
        LinhaDesenhada("Quadro de custas do processo", "Quadro de custas do processo", 80, 100),
        LinhaDesenhada("Item | Valor", "Item | Valor", caixas_px=celulas[0]),
        LinhaDesenhada("--- | ---"),
        LinhaDesenhada("Custas iniciais | R$ 120,00", "Custas iniciais | R$ 120,00", caixas_px=celulas[1]),
        LinhaDesenhada("Diligência do oficial | R$ 45,50", "Diligência do oficial | R$ 45,50", caixas_px=celulas[2]),
        LinhaDesenhada("Total das custas apuradas pela contadoria", "Total das custas apuradas pela contadoria", 80, 300),
    ]
    pagina = pagina_sintetica(linhas)
    segmentos = segmentar(pagina.texto)
    assert [s.tabela for s in segmentos] == [False, True, True, True, False]
    resultado = asyncio.run(linhas_do_worker(pagina))
    assert [pagina.texto[l["ini"] : l["fim"]] for l in resultado.linhas] == pagina.conteudos
    assert all(l["caixa"] is None for l in resultado.linhas[1:4])
    assert segmentar("Antes | depois\nsem separador") == segmentar("Antes | depois\nsem separador")
    assert [s.tabela for s in segmentar("Texto com | barra solta\nOutra linha")] == [False, False]
