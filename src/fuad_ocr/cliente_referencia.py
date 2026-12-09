"""Cliente de referência: converte a resposta v1 no `PaginaOcrLocal` do app cliente.

O app cliente espera, por página, `{texto, revisao, linhas}` ou `null` (a página vai
para a reserva da visão LLM). A revisão é guardada no cache só com até 32
caracteres (`textoCacheIo.ts`). O cliente real fica na spec de integração do
`fuad/next`; este módulo documenta o mapeamento em código executável.
"""

from __future__ import annotations

from typing import Any

TAMANHO_MAXIMO_REVISAO = 32


def para_paginas_ocr_local(resposta: dict[str, Any]) -> list[dict[str, Any] | None]:
    """`ok` vira `{texto, revisao, linhas}`; `sem_texto_util` e `erro` viram `None`."""
    revisao = resposta["modelo"]["revisao"]
    convertidas: list[dict[str, Any] | None] = []
    for pagina in resposta["paginas"]:
        if pagina["estado"] != "ok":
            convertidas.append(None)
            continue
        if not isinstance(revisao, str) or not 0 < len(revisao) <= TAMANHO_MAXIMO_REVISAO:
            raise ValueError("revisao fora do formato do app cliente")
        convertidas.append({"texto": pagina["texto"], "revisao": revisao, "linhas": list(pagina["linhas"])})
    return convertidas
