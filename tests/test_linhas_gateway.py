"""Linhas com caixa e confiança na resposta de `POST /v1/ocr`.

O worker de teste devolve o `texto` e as `linhas` que o `ler_pagina_com_linhas`
real produz com geração e detector sintéticos (`tests/apoio_linhas.py`); o
gateway converte os offsets para UTF-16, valida e monta a resposta.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import tempfile
import time

from hypothesis import given, settings
from hypothesis import strategies as st

from apoio_linhas import (
    LinhaDesenhada,
    comprimento_js,
    corpo_do_worker,
    fatia_js,
    iou,
    linha_valida_do_cliente,
    linhas_do_worker,
    pagina_sintetica,
)
from apoio_ocr import WorkerFalso, bearer, gateway, janela, jpeg, jpeg_corrompido
from conftest import ambiente_base

MARCADOR = "MARCADOR-UNICO-0004-l9q2"


def tres_linhas(**opcoes) -> list[LinhaDesenhada]:
    return [
        LinhaDesenhada("# Termo de audiência de instrução", "Termo de audiência de instrução", 80, 100, **opcoes),
        LinhaDesenhada(
            "Aos quatro dias do mês de novembro, na sala de audiências,",
            "Aos quatro dias do mês de novembro, na sala de audiências,",
            80,
            160,
            **opcoes,
        ),
        LinhaDesenhada(
            "- presentes o juiz, as partes e os seus advogados constituídos",
            "presentes o juiz, as partes e os seus advogados constituídos",
            80,
            204,
            **opcoes,
        ),
    ]


async def ler(montar, comportamentos: dict, paginas: list, ambiente: dict | None = None):
    worker = WorkerFalso(comportamentos)
    interna, _, _ = gateway(montar, worker, ambiente)
    resposta = await interna.post("/v1/ocr", headers=bearer(), **janela(paginas))
    assert resposta.status_code == 200
    return resposta.json()["paginas"]


async def test_pagina_sintetica_com_tres_linhas_conhecidas(montar):
    pagina = pagina_sintetica(tres_linhas())
    resultado = await linhas_do_worker(pagina)
    [lida] = await ler(montar, {"p1": corpo_do_worker(resultado)}, [(1, jpeg(rotulo="p1"))])
    assert lida["estado"] == "ok"
    assert len(lida["linhas"]) == 3
    for linha, conteudo, gabarito in zip(lida["linhas"], pagina.conteudos, pagina.gabarito):
        assert fatia_js(lida["texto"], linha["ini"], linha["fim"]) == conteudo
        assert linha["caixa"] is not None and iou(linha["caixa"], gabarito) >= 0.5
        assert linha_valida_do_cliente(linha)


async def test_linha_borrada_tem_confianca_menor(montar):
    linhas = tres_linhas()
    linhas[1].confianca = 0.97  # nítida
    linhas[2].confianca = 0.35  # desfoque forte: o vLLM fica inseguro nos tokens
    pagina = pagina_sintetica(linhas)
    [lida] = await ler(montar, {"p1": corpo_do_worker(await linhas_do_worker(pagina))}, [(1, jpeg(rotulo="p1"))])
    nitida, borrada = lida["linhas"][1]["confianca"], lida["linhas"][2]["confianca"]
    assert borrada < nitida
    assert 0 <= borrada <= 1 and 0 <= nitida <= 1


async def test_linha_sem_correspondencia_sai_sem_caixa(montar):
    conteudos = [
        "Certidão de intimação",
        "Certifico que intimei o réu na pessoa do seu advogado",
        "nos termos do despacho anterior",
        "e que a parte autora apresentou a petição com os documentos pedidos",
        "dentro do prazo legal de quinze dias",
    ]
    linhas = [LinhaDesenhada(c, c, 80, 100 + 44 * i) for i, c in enumerate(conteudos)]
    linhas[2].detectada = False  # fica sobre um fundo que o detector não marca
    pagina = pagina_sintetica(linhas)
    [lida] = await ler(montar, {"p1": corpo_do_worker(await linhas_do_worker(pagina))}, [(1, jpeg(rotulo="p1"))])
    assert lida["estado"] == "ok"
    assert len(lida["linhas"]) == 5
    assert lida["linhas"][2]["caixa"] is None
    assert lida["linhas"][2]["confianca"] > 0
    assert fatia_js(lida["texto"], lida["linhas"][2]["ini"], lida["linhas"][2]["fim"]) == conteudos[2]
    for indice in (0, 1, 3, 4):
        assert iou(lida["linhas"][indice]["caixa"], pagina.gabarito[indice]) >= 0.5


async def test_detector_indisponivel_nao_derruba_a_pagina(montar, caplog):
    pagina = pagina_sintetica(tres_linhas())

    async def detector_quebrado():
        raise RuntimeError(f"falha ao ler {MARCADOR} " + repr(jpeg(rotulo=MARCADOR)))

    with caplog.at_level(logging.DEBUG):
        resultado = await linhas_do_worker(pagina, detectar=detector_quebrado)
        [lida] = await ler(montar, {"p1": corpo_do_worker(resultado)}, [(1, jpeg(rotulo="p1"))])
    assert lida["estado"] == "ok"
    assert len(lida["linhas"]) == 3
    assert all(linha["caixa"] is None and 0 < linha["confianca"] <= 1 for linha in lida["linhas"])
    mensagens = [registro.getMessage() for registro in caplog.records]
    assert any("detector_falhou" in m and "RuntimeError" in m for m in mensagens)
    assert not any(MARCADOR in m or "\\xff\\xd8" in m for m in mensagens)


async def test_pagina_em_branco_volta_sem_linhas(montar):
    pagina = pagina_sintetica(tres_linhas())
    em_branco = {"texto": "  \n 12 \n", "linhas": [{"ini": 3, "fim": 5, "caixa": None, "confianca": 0.9}]}
    lidas = await ler(
        montar,
        {"p1": corpo_do_worker(await linhas_do_worker(pagina)), "branca": em_branco},
        [(1, jpeg(rotulo="p1")), (2, jpeg(rotulo="branca"))],
    )
    assert (lidas[1]["estado"], lidas[1]["linhas"]) == ("sem_texto_util", [])
    assert lidas[0]["estado"] == "ok" and len(lidas[0]["linhas"]) == 3


async def test_offsets_em_utf16_com_acentos_e_fora_do_bmp(montar):
    conteudos = [
        "Certidão da ação nº 𝔄-17 do cartório",
        "Conforme o § 2º do art. 485, a extinção do processo 𝔄",
        "sem resolução do mérito não impede nova ação 😀 da parte",
    ]
    pagina = pagina_sintetica([LinhaDesenhada(c, c, 80, 100 + 44 * i) for i, c in enumerate(conteudos)])
    [lida] = await ler(montar, {"p1": corpo_do_worker(await linhas_do_worker(pagina))}, [(1, jpeg(rotulo="p1"))])
    assert lida["estado"] == "ok"
    assert [fatia_js(lida["texto"], l["ini"], l["fim"]) for l in lida["linhas"]] == conteudos
    assert lida["linhas"][-1]["fim"] == comprimento_js(lida["texto"])
    assert lida["linhas"][-1]["fim"] > len(lida["texto"])  # contou os pares substitutos
    assert all(linha_valida_do_cliente(l) for l in lida["linhas"])


async def test_nada_das_linhas_sai_da_memoria(montar, caplog, tmp_path, monkeypatch):
    linhas = tres_linhas()
    linhas[1] = LinhaDesenhada(f"Aos quatro dias do mês {MARCADOR}", f"Aos quatro dias do mês {MARCADOR}", 80, 160)
    pagina = pagina_sintetica(linhas)
    escritas: list[str] = []
    abrir = os.open

    def vigiar(caminho, flags, *args, **kwargs):
        if flags & (os.O_WRONLY | os.O_RDWR | os.O_CREAT):
            escritas.append(str(caminho))
        return abrir(caminho, flags, *args, **kwargs)

    worker = WorkerFalso({})
    interna, _, _ = gateway(montar, worker)
    monkeypatch.setattr(tempfile, "tempdir", str(tmp_path))
    monkeypatch.setattr(os, "open", vigiar)
    with caplog.at_level(logging.DEBUG):
        worker.comportamentos["p1"] = corpo_do_worker(await linhas_do_worker(pagina))
        resposta = await interna.post("/v1/ocr", headers=bearer(), **janela([(1, jpeg(rotulo="p1"))]))
    lida = resposta.json()["paginas"][0]
    assert MARCADOR in lida["texto"] and len(lida["linhas"]) == 3
    assert not any(MARCADOR in registro.getMessage() for registro in caplog.records)
    assert escritas == []
    assert list(tmp_path.iterdir()) == []


async def test_linha_so_tem_os_quatro_campos(montar):
    pagina = pagina_sintetica(tres_linhas())
    corpo = corpo_do_worker(await linhas_do_worker(pagina))
    texto = corpo["texto"] + "\nlinha quatro do termo\nlinha cinco do termo"
    inicio = len(corpo["texto"]) + 1
    linhas = [dict(l, texto=MARCADOR, rotulo="extra") for l in corpo["linhas"]]
    linhas += [
        {"ini": inicio, "fim": inicio + 21, "caixa": None, "confianca": 0.9, "texto": MARCADOR},
        {"ini": inicio + 22, "fim": inicio + 42, "caixa": None, "confianca": 0.9, "teor": MARCADOR},
    ]
    [lida] = await ler(montar, {"p1": {"texto": texto, "linhas": linhas}}, [(1, jpeg(rotulo="p1"))])
    assert len(lida["linhas"]) == 5
    assert all(set(linha) == {"ini", "fim", "caixa", "confianca"} for linha in lida["linhas"])
    assert MARCADOR not in json.dumps(lida["linhas"])


async def test_detector_atrasado_nao_estoura_o_prazo(montar):
    from fuad_ocr.alinhamento import ConfigDetector

    pagina = pagina_sintetica(tres_linhas())

    async def gerar():
        await asyncio.sleep(0.05)
        return pagina.texto, pagina.tokens

    async def detector_lento():
        await asyncio.sleep(2.0)
        return pagina.poligonos

    ambiente = ambiente_base(FUAD_OCR_PRAZO_PEDIDO_S="1.0", FUAD_OCR_WORKER_TIMEOUT_CONEXAO_S="0.1")
    inicio = time.monotonic()
    resultado = await linhas_do_worker(pagina, gerar=gerar, detectar=detector_lento, config=ConfigDetector(teto_s=0.1))
    assert time.monotonic() - inicio < 0.5
    [lida] = await ler(montar, {"p1": corpo_do_worker(resultado)}, [(1, jpeg(rotulo="p1"))], ambiente)
    assert time.monotonic() - inicio < 1.0
    assert lida["estado"] == "ok"
    assert len(lida["linhas"]) == 3 and all(l["caixa"] is None for l in lida["linhas"])


async def test_servico_nao_aplica_limiar_de_confianca(montar):
    pagina = pagina_sintetica(tres_linhas(confianca=0.08))
    [lida] = await ler(montar, {"p1": corpo_do_worker(await linhas_do_worker(pagina))}, [(1, jpeg(rotulo="p1"))])
    assert lida["estado"] == "ok"
    assert len(lida["linhas"]) == 3
    assert all(0 <= l["confianca"] < 0.2 for l in lida["linhas"])


async def test_pagina_com_erro_volta_sem_linhas(montar):
    pagina = pagina_sintetica(tres_linhas())
    lidas = await ler(
        montar,
        {"p1": corpo_do_worker(await linhas_do_worker(pagina))},
        [(1, jpeg(rotulo="p1")), (2, jpeg_corrompido("p1"))],
    )
    assert (lidas[1]["estado"], lidas[1]["causa"], lidas[1]["linhas"]) == ("erro", "imagem_invalida", [])
    assert lidas[0]["estado"] == "ok" and len(lidas[0]["linhas"]) == 3


async def test_prazo_esgotado_volta_sem_linhas(montar):
    pagina = pagina_sintetica(tres_linhas())
    corpo = corpo_do_worker(await linhas_do_worker(pagina))
    ambiente = ambiente_base(FUAD_OCR_PRAZO_PEDIDO_S="1.0", FUAD_OCR_WORKER_TIMEOUT_CONEXAO_S="0.1")
    lidas = await ler(
        montar,
        {"rapida": dict(corpo, atraso=0.1), "lenta": dict(corpo, atraso=2.0)},
        [(1, jpeg(rotulo="rapida")), (2, jpeg(rotulo="lenta"))],
        ambiente,
    )
    assert (lidas[1]["estado"], lidas[1]["causa"], lidas[1]["linhas"]) == ("erro", "prazo_esgotado", [])
    assert lidas[0]["estado"] == "ok" and len(lidas[0]["linhas"]) == 3


_CARACTERES = st.sampled_from(list("abcçãéíõúAZ §º0123456789.,") + ["𝔄", "😀", "𐍈", "🀄"])


@settings(max_examples=200, deadline=None)
@given(
    pedacos=st.lists(st.text(_CARACTERES, min_size=1, max_size=12), min_size=1, max_size=12),
    dados=st.data(),
)
def test_recorte_utf16_igual_ao_recorte_por_code_point(pedacos, dados):
    from fuad_ocr.linhas import linhas_da_pagina

    texto = "\n".join(pedacos)
    cortes = sorted(set(dados.draw(st.lists(st.integers(0, len(texto)), min_size=2, max_size=20))))
    intervalos = [(a, b) for a, b in zip(cortes[::2], cortes[1::2]) if a < b]
    bruto = [{"ini": a, "fim": b, "caixa": None, "confianca": 0.9} for a, b in intervalos]
    convertidas = linhas_da_pagina(texto, bruto)
    assert len(convertidas) == len(intervalos)
    unidades = texto.encode("utf-16-le")
    for (a, b), linha in zip(intervalos, convertidas):
        assert fatia_js(texto, linha["ini"], linha["fim"]) == texto[a:b]
        for offset in (linha["ini"], linha["fim"]):
            if offset < comprimento_js(texto):
                unidade = int.from_bytes(unidades[2 * offset : 2 * offset + 2], "little")
                assert not 0xDC00 <= unidade <= 0xDFFF  # nunca no meio de um par substituto


async def test_conversao_para_utf16_acontece_no_gateway(montar):
    primeira = "𝔄 Primeira linha do termo com letras bastantes para a régua do app cliente"
    segunda = "Segunda linha do termo de audiência com outras letras para passar na régua"
    texto = f"{primeira}\n{segunda}"
    caixa = [0.08, 0.1, 0.5, 0.02]
    linhas = [
        {"ini": 0, "fim": len(primeira), "caixa": caixa, "confianca": 0.9},
        {"ini": len(primeira) + 1, "fim": len(texto), "caixa": caixa, "confianca": 0.8},
    ]
    [lida] = await ler(montar, {"p1": {"texto": texto, "linhas": linhas}}, [(1, jpeg(rotulo="p1"))])
    assert lida["linhas"][1]["ini"] == linhas[1]["ini"] + 1
    assert lida["linhas"][1]["fim"] == linhas[1]["fim"] + 1
    assert fatia_js(lida["texto"], lida["linhas"][1]["ini"], lida["linhas"][1]["fim"]) == segunda
    assert all(linha_valida_do_cliente(l) for l in lida["linhas"])


async def test_linhas_malformadas_do_worker_nao_derrubam_a_pagina(montar):
    texto = (
        "Linha um do termo com letras bastantes\nLinha dois do termo\n"
        "Linha três do termo de audiência e mais letras para passar na régua do app cliente"
    )
    linhas = [
        {"ini": 0, "fim": 38, "caixa": [0.9, 0.1, 0.2, 0.02], "confianca": 0.9},  # x + w > 1: caixa vira null
        {"ini": 10, "fim": 20, "caixa": None, "confianca": 0.9},  # sobreposta: descartada
        {"ini": 39, "fim": 58, "caixa": None, "confianca": 1.5},  # confiança fora de [0, 1]: descartada
        {"ini": True, "fim": 58, "caixa": None, "confianca": 0.9},  # booleano não é inteiro
        {"ini": 59, "fim": 999, "caixa": None, "confianca": 0.9},  # passa do texto
        {"ini": 59, "fim": len(texto), "caixa": [0.1, 0.2, 0.5, "x"], "confianca": 0.7},
        "lixo",
    ]
    lidas = await ler(
        montar,
        {"a": {"texto": texto, "linhas": linhas}, "b": {"texto": texto, "linhas": {"nao": "lista"}}},
        [(1, jpeg(rotulo="a")), (2, jpeg(rotulo="b"))],
    )
    assert [l["estado"] for l in lidas] == ["ok", "ok"]
    assert lidas[0]["linhas"] == [
        {"ini": 0, "fim": 38, "caixa": None, "confianca": 0.9},
        {"ini": 59, "fim": len(texto), "caixa": None, "confianca": 0.7},
    ]
    assert lidas[1]["linhas"] == []
