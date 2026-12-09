"""Página curta com texto real volta `ok`.

Abaixo de 100 letras, a página só é `ok` com o mínimo da página curta, menos de 1% de
controles, pelo menos uma linha com caixa do detector e metade das letras dentro
dessas linhas. O worker de teste devolve texto e linhas sintéticos (offsets em code
points); o gateway real converte, aplica a régua e monta a resposta.
"""

from __future__ import annotations

import pytest

from apoio_ocr import WorkerFalso, bearer, gateway, janela, jpeg
from fuad_ocr.resultado import MINIMO_DE_LETRAS_CURTA, letras_ancoradas, pagina_do_texto

CAIXA = [0.1, 0.1, 0.6, 0.04]


def _linhas(texto: str, ancoradas: list[bool]) -> list[dict]:
    """Uma linha do worker por linha do texto; `ancoradas[i]` diz se a linha i tem caixa."""
    linhas, inicio = [], 0
    for trecho, com_caixa in zip(texto.split("\n"), ancoradas, strict=True):
        fim = inicio + len(trecho)
        if fim > inicio:
            caixa = [0.1, 0.1 + 0.05 * len(linhas), 0.6, 0.04] if com_caixa else None
            linhas.append({"ini": inicio, "fim": fim, "caixa": caixa, "confianca": 0.9})
        inicio = fim + 1
    return linhas


def _letras(texto: str) -> int:
    return sum(1 for c in texto if c.isalpha())


COMPROVANTE = "Comprovante de pagamento\nValor R$ 150,00\nBanco Exemplo 05/11/2026"
ASSINATURA = "Assinatura"
CARIMBO = "CARIMBO"
# Página em branco com ruído em que o modelo inventa um modelo de documento: nenhuma
# linha com caixa, como a alucinação medida no aceite.
ALUCINACAO = "Título do documento\nSeção um\nItem a\nItem b\nAssinatura do responsável"


async def _ler(montar, comportamentos: dict) -> dict[int, dict]:
    worker = WorkerFalso(comportamentos)
    interna, _, _ = gateway(montar, worker)
    paginas = [(numero, jpeg(rotulo=rotulo)) for numero, rotulo in enumerate(comportamentos, start=1)]
    resposta = await interna.post("/v1/ocr", headers=bearer(), **janela(paginas))
    assert resposta.status_code == 200
    return {p["numero"]: p for p in resposta.json()["paginas"]}


async def test_comprovante_curto_com_detector_volta_ok(montar):
    assert MINIMO_DE_LETRAS_CURTA <= _letras(COMPROVANTE) < 100
    paginas = await _ler(montar, {"comprovante": {"texto": COMPROVANTE, "linhas": _linhas(COMPROVANTE, [True] * 3)}})
    assert paginas[1]["estado"] == "ok"
    assert paginas[1]["texto"] == COMPROVANTE
    assert len(paginas[1]["linhas"]) == 3 and all(l["caixa"] is not None for l in paginas[1]["linhas"])


async def test_so_carimbo_ou_assinatura_continua_sem_texto_util(montar):
    carimbo_com_invencao = CARIMBO + "\n" + "Texto que o detector não viu na página inteira"
    paginas = await _ler(
        montar,
        {
            "assinatura": {"texto": ASSINATURA, "linhas": _linhas(ASSINATURA, [True])},
            "carimbo": {"texto": CARIMBO, "linhas": _linhas(CARIMBO, [True])},
            # Só o carimbo tem caixa; o resto foi inventado: menos da metade das letras ancoradas.
            "inventado": {"texto": carimbo_com_invencao, "linhas": _linhas(carimbo_com_invencao, [True, False])},
        },
    )
    for numero in (1, 2, 3):
        assert paginas[numero]["estado"] == "sem_texto_util"
        assert "texto" in paginas[numero] and paginas[numero]["texto"] == "" and paginas[numero]["linhas"] == []


async def test_pagina_em_branco_com_ruido_e_texto_inventado_continua_barrada(montar):
    assert MINIMO_DE_LETRAS_CURTA <= _letras(ALUCINACAO) < 100
    paginas = await _ler(
        montar,
        {
            "ruido": {"texto": ALUCINACAO, "linhas": _linhas(ALUCINACAO, [False] * 5)},
            "sem-linhas": {"texto": ALUCINACAO},
            "vazia": {"texto": ""},
        },
    )
    assert [paginas[n]["estado"] for n in (1, 2, 3)] == ["sem_texto_util"] * 3


@pytest.mark.parametrize(
    ("texto", "ancoradas", "estado"),
    [
        ("a" * (MINIMO_DE_LETRAS_CURTA - 1), [True], "sem_texto_util"),
        ("a" * MINIMO_DE_LETRAS_CURTA, [True], "ok"),
        # Exatamente metade das letras ancoradas basta; menos que a metade, não.
        ("a" * MINIMO_DE_LETRAS_CURTA + "\n" + "b" * MINIMO_DE_LETRAS_CURTA, [True, False], "ok"),
        ("a" * MINIMO_DE_LETRAS_CURTA + "\n" + "b" * (MINIMO_DE_LETRAS_CURTA + 1), [True, False], "sem_texto_util"),
        # 1% ou mais de controles barra a página curta, como barra a longa.
        ("a" * MINIMO_DE_LETRAS_CURTA + "\x01", [True], "sem_texto_util"),
        # 100 letras sem caixa continuam `ok`, como antes (régua do app cliente).
        ("a" * 100, [False], "ok"),
    ],
)
def test_limites_da_regua_curta(texto, ancoradas, estado):
    from fuad_ocr.linhas import linhas_da_pagina

    linhas = linhas_da_pagina(texto, _linhas(texto, ancoradas))
    assert pagina_do_texto(1, texto, 0, linhas).estado == estado


def test_letras_ancoradas_em_utf16_com_par_substituto():
    from fuad_ocr.linhas import linhas_da_pagina

    texto = "😀 xx\nComprovante pago"
    # A segunda linha tem caixa; o emoji ocupa duas unidades UTF-16 antes dela.
    linhas = linhas_da_pagina(texto, _linhas(texto, [False, True]))
    assert letras_ancoradas(texto, linhas) == _letras("Comprovante pago")
    assert letras_ancoradas(texto, []) == 0
