"""`python -m fuad_ocr`: lê a configuração e sobe as duas escutas do gateway."""

from __future__ import annotations

import asyncio
import logging
import os
import sys

from fuad_ocr.configuracao import ErroDeConfiguracao, carregar
from fuad_ocr.escutas import servir
from fuad_ocr.glitchtip import RelatorGlitchtip
from fuad_ocr.ocr import criar_gateway
from fuad_ocr.saude import carregar_saude


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    relator = None
    try:
        config = carregar(os.environ)
        saude = carregar_saude(os.environ)
        # Relato de erros opcional, para qualquer servidor compatível com o protocolo do Sentry (ex.: GlitchTip).
        if saude.glitchtip_dsn:
            relator = RelatorGlitchtip(saude.glitchtip_dsn, ambiente=config.ambiente)
        # A página do canário ausente ou alterada também impede a subida.
        apps = criar_gateway(config, saude=saude, relator=relator)
    except ErroDeConfiguracao as erro:
        print(f"configuração inválida: {erro}", file=sys.stderr)
        return 2
    if relator is not None:
        relator.instalar()
    try:
        asyncio.run(servir(config, apps))
    except ValueError as erro:
        print(f"configuração inválida: {erro}", file=sys.stderr)
        return 2
    finally:
        if relator is not None:
            relator.fechar()
    return 0


if __name__ == "__main__":
    sys.exit(main())
