"""Escritório e consumidor de cada pedido do app cliente saem do token e da entrada."""

from __future__ import annotations

from apoio_ocr import WorkerFalso, bearer, gateway, janela, jpeg


async def test_desktop_usa_o_escritorio_do_token(montar, painel):
    painel.emitir("pessoa-a", contaId="esc-a")
    usos: list = []
    _, publica, _ = gateway(montar, WorkerFalso(), usos=usos)
    resposta = await publica.post("/v1/ocr", headers=bearer("pessoa-a"), **janela([(1, jpeg())], escritorio="esc-b"))
    assert resposta.status_code == 200
    assert [(u.consumidor, u.escritorio) for u in usos] == [("app-desktop", "esc-a")]


async def test_web_usa_o_escritorio_do_token_na_entrada_interna(montar, painel):
    painel.emitir("pessoa-web", contaId="esc-a", aud=None, instalacaoId="instalacao-web", features=["web", "ocr"])
    usos: list = []
    interna, _, _ = gateway(montar, WorkerFalso(), usos=usos)
    resposta = await interna.post(
        "/v1/ocr",
        headers={**bearer("pessoa-web"), "X-Forwarded-Host": "ocr.example.com"},
        **janela([(1, jpeg()), (2, jpeg())], escritorio=None),
    )
    assert resposta.status_code == 200
    assert [(u.consumidor, u.escritorio, u.totais) for u in usos] == [("app-web", "esc-a", {"ok": 2})]
