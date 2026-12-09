"""Log por página do gateway: só contagens, para diagnosticar `sem_texto_util` sem ler a página.

Cada página do pedido deixa uma linha `pagina` com a correlação, o número, o estado,
as letras do markdown, as linhas do detector e as linhas com caixa. Nenhum texto,
linha, caixa ou escritório pode aparecer no log.
"""

from __future__ import annotations

import logging
import re

from apoio_ocr import WorkerFalso, bearer, gateway, janela, jpeg, jpeg_corrompido
from conftest import TOKEN_INDEXADOR

MARCADOR = "MARCADOR-UNICO-LOGPAG-7f3k"
ESCRITORIO = "0190f0c2-0000-7000-8000-00000000e5c0"
_LINHA = re.compile(
    r"pagina correlacao=(?P<correlacao>[0-9a-f]{32}) numero=(?P<numero>\d+) estado=(?P<estado>\w+)"
    r" letras=(?P<letras>\d+) linhas=(?P<linhas>\d+) linhas_com_caixa=(?P<com_caixa>\d+)$"
)


def _linhas_de_pagina(caplog) -> dict[int, dict[str, str]]:
    achadas = {}
    for registro in caplog.records:
        if registro.name != "fuad_ocr.ocr" or not registro.getMessage().startswith("pagina "):
            continue
        casamento = _LINHA.fullmatch(registro.getMessage())
        assert casamento, f"linha fora do formato: {registro.getMessage()!r}"
        achadas[int(casamento["numero"])] = casamento.groupdict()
    return achadas


def _linhas(texto: str, *, com_caixa: int, sem_caixa: int) -> list[dict]:
    """Linhas do worker (offsets em code points) sobre trechos consecutivos do texto."""
    linhas, inicio = [], 0
    passo = max(1, len(texto) // max(1, com_caixa + sem_caixa))
    for indice in range(com_caixa + sem_caixa):
        fim = min(len(texto), inicio + passo)
        caixa = [0.1, 0.05 * indice, 0.5, 0.04] if indice < com_caixa else None
        linhas.append({"ini": inicio, "fim": fim, "caixa": caixa, "confianca": 0.9})
        inicio = fim
    return linhas


async def test_uma_linha_por_pagina_com_contagens_e_sem_texto(montar, caplog):
    caplog.set_level(logging.DEBUG)
    longo = f"{MARCADOR} " + "Termo de audiência com texto suficiente para a régua. " * 3
    curto = f"Comprovante {MARCADOR} pago"
    worker = WorkerFalso(
        {
            "longa": {"texto": longo, "linhas": _linhas(longo, com_caixa=2, sem_caixa=1)},
            "curta": {"texto": curto, "linhas": _linhas(curto, com_caixa=0, sem_caixa=1)},
            "branca": {"texto": ""},
            "quebra": {"status": 500, "corpo": f'{{"erro": "{MARCADOR}"}}'.encode()},
        }
    )
    interna, _, _ = gateway(montar, worker)
    paginas = [
        (1, jpeg(rotulo="longa")),
        (2, jpeg(rotulo="curta")),
        (3, jpeg(rotulo="branca")),
        (4, jpeg(rotulo="quebra")),
        (5, jpeg_corrompido(rotulo=MARCADOR)),
    ]
    resposta = await interna.post("/v1/ocr", headers=bearer(), **janela(paginas, escritorio=ESCRITORIO))
    assert resposta.status_code == 200

    achadas = _linhas_de_pagina(caplog)
    assert sorted(achadas) == [1, 2, 3, 4, 5]
    assert {a["correlacao"] for a in achadas.values()} == {resposta.headers["x-correlacao"]}
    letras = lambda texto: sum(1 for c in texto if c.isalpha())  # noqa: E731
    assert achadas[1] | {"correlacao": ""} == {
        "correlacao": "", "numero": "1", "estado": "ok", "letras": str(letras(longo)), "linhas": "3", "com_caixa": "2"
    }
    # A página curta volta `sem_texto_util`, mas o log guarda o que o worker leu antes da régua.
    assert (achadas[2]["estado"], achadas[2]["letras"], achadas[2]["linhas"], achadas[2]["com_caixa"]) == (
        "sem_texto_util", str(letras(curto)), "1", "0"
    )
    assert (achadas[3]["estado"], achadas[3]["letras"], achadas[3]["linhas"]) == ("sem_texto_util", "0", "0")
    assert (achadas[4]["estado"], achadas[4]["letras"]) == ("erro", "0")
    assert (achadas[5]["estado"], achadas[5]["letras"]) == ("erro", "0")

    for segredo in (MARCADOR, "Termo", "Comprovante", "audiência", ESCRITORIO, TOKEN_INDEXADOR, "caixa=["):
        assert segredo not in caplog.text, f"{segredo} vazou no log"


async def test_pedido_de_pdf_tambem_registra_cada_pagina(montar, caplog):
    from apoio_pdf import pdf_sintetico, pedido_pdf

    caplog.set_level(logging.INFO)
    worker = WorkerFalso()
    interna, _, _ = gateway(montar, worker)
    resposta = await interna.post("/v1/ocr", headers=bearer(), **pedido_pdf(pdf_sintetico(2), escritorio=ESCRITORIO))
    assert resposta.status_code == 200
    achadas = _linhas_de_pagina(caplog)
    assert sorted(achadas) == [1, 2]
    assert all(a["estado"] == "ok" and int(a["letras"]) >= 100 for a in achadas.values())
    assert ESCRITORIO not in caplog.text


async def test_recusa_nao_registra_pagina(montar, caplog):
    caplog.set_level(logging.DEBUG)
    worker = WorkerFalso()
    interna, _, _ = gateway(montar, worker)
    resposta = await interna.post("/v1/ocr", headers=bearer(), **janela([], escritorio=ESCRITORIO))
    assert resposta.status_code == 400
    assert _linhas_de_pagina(caplog) == {}
    assert not worker.chamadas
