"""The committed `.env*.example` files load as valid configuration."""

from __future__ import annotations

from pathlib import Path

from fuad_ocr.configuracao import carregar
from fuad_ocr.saude import carregar_saude
from fuad_ocr.worker.configuracao import carregar_worker

RAIZ = Path(__file__).resolve().parent.parent


def ler_env(nome: str, **extra: str) -> dict[str, str]:
    valores: dict[str, str] = {}
    for linha in (RAIZ / nome).read_text(encoding="utf-8").splitlines():
        linha = linha.strip()
        if linha and not linha.startswith("#"):
            chave, _, valor = linha.partition("=")
            valores[chave] = valor
    valores.update(extra)
    return valores


def test_exemplo_do_gateway_carrega():
    ambiente = ler_env(".env.example")
    config = carregar(ambiente)
    assert config.escuta_interna.porta == 8080 and config.escuta_publica.porta == 8081
    assert config.painel_licenca_url == ""
    carregar_saude(ambiente)


def test_exemplo_do_worker_carrega():
    config = carregar_worker(ler_env(".env.worker.example", FUAD_OCR_PESOS_SHA256="a" * 64))
    assert config.escuta.porta == 8100
