"""Confere um worker novo antes da troca: handshake e canário, sem tráfego.

Uso, de dentro do contêiner do gateway (a única origem que o worker aceita):

    python -m fuad_ocr.conferir_worker --url http://192.0.2.2:8101 [--segredo-env NOME]

O segredo do canal vem da variável indicada (padrão `FUAD_OCR_WORKER_SEGREDO`), e o
modelo e o hash esperados de `FUAD_OCR_WORKER_MODELO` e `FUAD_OCR_WORKER_PESOS_SHA256`.
Imprime em JSON o estado do worker e do canário, sem segredo nem texto lido, e sai
com 0 (conferido), 1 (não conferido) ou 2 (configuração inválida).
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from collections.abc import Mapping
from typing import Any
from urllib.parse import urlsplit

import httpx

from fuad_ocr import canario
from fuad_ocr.cliente_worker import ClienteWorker
from fuad_ocr.configuracao import ErroDeConfiguracao, _numero_positivo
from fuad_ocr.metricas import Metricas
from fuad_ocr.saude import ConfigSaude, Saude, carregar_saude
from fuad_ocr.vagas import Vagas

SEGREDO_PADRAO = "FUAD_OCR_WORKER_SEGREDO"


async def conferir(
    url: str,
    segredo: str,
    config: ConfigSaude,
    *,
    timeout_conexao_s: float = 3.0,
    transporte: httpx.AsyncBaseTransport | None = None,
) -> tuple[dict[str, Any], int]:
    cliente = ClienteWorker(url, segredo, timeout_conexao_s=timeout_conexao_s, transporte=transporte)
    vagas = Vagas(1, 1.0)
    saude = Saude(config, cliente, vagas, Metricas(vagas), pagina=canario.carregar())
    await saude.sondar()
    if saude.worker_estado == "ok":
        await saude.rodar_canario()
    resumo, _ = saude.resumo()
    conferido = saude.worker_estado == "ok" and saude.canario_estado == "ok"
    return resumo, 0 if conferido else 1


def _url(bruta: str) -> str:
    partes = urlsplit(bruta)
    if partes.scheme not in ("http", "https") or not partes.hostname:
        raise ErroDeConfiguracao("--url")
    return bruta


def main(argv: list[str] | None = None, ambiente: Mapping[str, str] | None = None) -> int:
    leitor = argparse.ArgumentParser(prog="python -m fuad_ocr.conferir_worker", description=__doc__.splitlines()[0])
    leitor.add_argument("--url", required=True, help="endereço do worker novo, por exemplo http://192.0.2.2:8101")
    leitor.add_argument("--segredo-env", default=SEGREDO_PADRAO, help="variável com o segredo do canal do worker novo")
    argumentos = leitor.parse_args(sys.argv[1:] if argv is None else argv)
    ambiente = os.environ if ambiente is None else ambiente
    try:
        url = _url(argumentos.url)
        config = carregar_saude(ambiente)
        segredo = ambiente.get(argumentos.segredo_env, "").strip()
        if not segredo:
            raise ErroDeConfiguracao(argumentos.segredo_env)
        timeout = _numero_positivo(ambiente, "FUAD_OCR_WORKER_TIMEOUT_CONEXAO_S", 3.0)
        canario.carregar()
    except ErroDeConfiguracao as erro:
        print(f"configuração inválida: {erro}", file=sys.stderr)
        return 2
    resumo, codigo = asyncio.run(conferir(url, segredo, config, timeout_conexao_s=timeout))
    print(json.dumps(resumo, ensure_ascii=False, indent=2))
    return codigo


if __name__ == "__main__":
    sys.exit(main())
