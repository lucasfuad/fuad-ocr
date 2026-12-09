"""Prazo por página, falha do worker e worker que some no meio do pedido.

Os prazos dos cenários (5 s, 90 s, 50 s por página) foram escalados para frações
de segundo, mantendo as proporções do Gherkin, para a suíte comum continuar rápida.
"""

from __future__ import annotations

import asyncio
import json
import logging
import time

from apoio_ocr import MODELO, TEXTO_UTIL, WorkerFalso, bearer, esperar, gateway, janela, jpeg
from conftest import ambiente_base

MARCADOR = "MARCADOR-UNICO-0003-w7b1"


async def test_prazo_esgotado_preserva_o_que_foi_lido(montar):
    from fuad_ocr.configuracao import carregar

    ambiente = ambiente_base(FUAD_OCR_PRAZO_PEDIDO_S="1.0", FUAD_OCR_WORKER_TIMEOUT_CONEXAO_S="0.1")
    assert carregar(ambiente).prazo_interno_s == 1.0
    worker = WorkerFalso({"rapida": {"atraso": 0.1}, "lenta": {"atraso": 2.0}})
    interna, _, tratador = gateway(montar, worker, ambiente)
    inicio = time.monotonic()
    resposta = await interna.post(
        "/v1/ocr", headers=bearer(), **janela([(1, jpeg(rotulo="rapida")), (2, jpeg(rotulo="lenta"))])
    )
    assert time.monotonic() - inicio < 1.0
    assert resposta.status_code == 200
    paginas = resposta.json()["paginas"]
    assert paginas[0]["estado"] == "ok"
    assert (paginas[1]["estado"], paginas[1]["causa"]) == ("erro", "prazo_esgotado")
    await esperar(lambda: tratador.vagas.em_uso_total == 0)


async def test_falha_do_worker_numa_pagina_nao_vaza_conteudo(montar, caplog):
    worker = WorkerFalso(
        {
            "quebra": {"status": 500, "corpo": f"Traceback: falha ao ler {MARCADOR}".encode()},
            "estranha": {"status": 200, "corpo": f"nao e json {MARCADOR}".encode()},
            "segredo": {"status": 401, "corpo": MARCADOR.encode()},
        }
    )
    interna, _, _ = gateway(montar, worker)
    with caplog.at_level(logging.DEBUG):
        resposta = await interna.post(
            "/v1/ocr",
            headers=bearer(),
            **janela(
                [
                    (1, jpeg(rotulo="a")),
                    (2, jpeg(rotulo=f"quebra {MARCADOR}")),
                    (3, jpeg(rotulo="estranha")),
                    (4, jpeg(rotulo="segredo")),
                ]
            ),
        )
    assert resposta.status_code == 200
    paginas = resposta.json()["paginas"]
    assert [p["estado"] for p in paginas] == ["ok", "erro", "erro", "erro"]
    assert {p["causa"] for p in paginas[1:]} == {"falha_do_motor"}
    assert MARCADOR not in resposta.text
    assert not any(MARCADOR in registro.getMessage() for registro in caplog.records)


async def test_worker_que_cai_no_meio_do_pedido(montar):
    worker = WorkerFalso({"p3": {"conexao": True}, "p4": {"conexao": True}, "p2": {"atraso": 0.05}})
    interna, _, _ = gateway(montar, worker)
    resposta = await interna.post(
        "/v1/ocr",
        headers=bearer(),
        **janela([(1, jpeg(rotulo="p1")), (2, jpeg(rotulo="p2")), (3, jpeg(rotulo="p3")), (4, jpeg(rotulo="p4"))]),
    )
    assert resposta.status_code == 200
    paginas = resposta.json()["paginas"]
    assert [p["estado"] for p in paginas] == ["ok", "ok", "erro", "erro"]
    assert {p["causa"] for p in paginas[2:]} == {"motor_indisponivel"}
    assert resposta.json()["modelo"]["nome"] == MODELO


async def test_paginas_nao_enviadas_ficam_retidas_quando_o_consumidor_desiste(montar):
    from fuad_ocr.aplicacao import criar_aplicacoes
    from fuad_ocr.cliente_worker import ClienteWorker
    from fuad_ocr.configuracao import carregar
    from fuad_ocr.ocr import criar_tratador_ocr

    config = carregar(ambiente_base(FUAD_OCR_PARTE_POR_CONSUMIDOR="0.125"))
    worker = WorkerFalso({"segura": {"segurar": True}})
    cliente = ClienteWorker(config.worker_url, config.worker_segredo, timeout_conexao_s=1, transporte=worker.transporte())
    tratador = criar_tratador_ocr(config, cliente)
    app = criar_aplicacoes(config, tratador_ocr=tratador).interna
    import httpx

    argumentos = janela([(n, jpeg(rotulo="segura")) for n in range(1, 4)])
    pedido = httpx.Client().build_request("POST", "http://gateway/v1/ocr", headers=bearer(), **argumentos)
    corpo = pedido.read()
    desistiu = asyncio.Event()
    mensagens = [{"type": "http.request", "body": corpo, "more_body": False}]

    async def receber():
        if mensagens:
            return mensagens.pop(0)
        await desistiu.wait()
        return {"type": "http.disconnect"}

    async def enviar(mensagem):
        return None

    escopo = {
        "type": "http",
        "asgi": {"version": "3.0"},
        "http_version": "1.1",
        "method": "POST",
        "scheme": "http",
        "path": "/v1/ocr",
        "raw_path": b"/v1/ocr",
        "query_string": b"",
        "headers": [(k.lower().encode(), v.encode()) for k, v in pedido.headers.items()],
        "client": ("127.0.0.1", 1),
        "server": ("gateway", 80),
    }
    tarefa = asyncio.create_task(app(escopo, receber, enviar))
    await esperar(lambda: worker.em_voo == 1)
    desistiu.set()
    await asyncio.wait_for(tarefa, 2)
    assert len(worker.chamadas) == 1
    assert tratador.vagas.em_uso_total == 0


async def test_prazo_de_90_s_no_host_publico(montar, painel):
    from fuad_ocr.configuracao import carregar

    assert carregar(ambiente_base()).prazo_publico_s == 90
    painel.emitir("pessoa-desktop")
    ambiente = ambiente_base(FUAD_OCR_PRAZO_PUBLICO_S="1.0", FUAD_OCR_WORKER_TIMEOUT_CONEXAO_S="0.1")
    worker = WorkerFalso({"lenta": {"atraso": 0.6}}, serializar=True)
    _, publica, _ = gateway(montar, worker, ambiente)
    inicio = time.monotonic()
    resposta = await publica.post(
        "/v1/ocr", headers=bearer("pessoa-desktop"), **janela([(n, jpeg(rotulo="lenta")) for n in (1, 2, 3)], escritorio=None)
    )
    assert time.monotonic() - inicio < 1.0
    assert resposta.status_code == 200
    estados = [(p["estado"], p.get("causa")) for p in resposta.json()["paginas"]]
    assert estados.count(("ok", None)) == 1
    assert estados.count(("erro", "prazo_esgotado")) == 2
    assert json.loads(resposta.text)["paginas"][0]["texto"] == TEXTO_UTIL
