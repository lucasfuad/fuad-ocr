"""`python -m fuad_ocr.worker`: confere os pesos e sobe o adaptador do worker.

Códigos de saída: 0 ao terminar normalmente; 2 configuração inválida (cita só o nome
da variável); 3 `pesos_divergentes` (cita só o caminho relativo do arquivo); 4 saída da
reciclagem, com o worker parado, para o Docker religar o processo;
6 `rede_indisponivel`: o endereço da escuta (o IP da interface de rede do host) não apareceu dentro de
`FUAD_OCR_ESPERA_REDE_S`, e o Docker religa o processo para esperar de novo.
"""

from __future__ import annotations

import asyncio
import logging
import os
import socket
import sys
import time
from collections.abc import Callable, Mapping

from starlette.types import ASGIApp

from fuad_ocr.configuracao import ErroDeConfiguracao, _numero_positivo
from fuad_ocr.worker.aplicacao import criar_aplicacao
from fuad_ocr.worker.configuracao import ConfigWorker, carregar_worker
from fuad_ocr.worker.detector import criar_detector
from fuad_ocr.worker.motor import MotorVllm
from fuad_ocr.worker.pesos import PesosDivergentes, conferir_pesos
from fuad_ocr.worker.reciclagem import Reciclagem

CODIGO_RECICLAGEM = 4
CODIGO_SEM_REDE = 6
ESPERA_REDE_S = 300.0

registro = logging.getLogger("fuad_ocr.worker")


def endereco_disponivel(host: str) -> bool:
    """O endereço é desta máquina: dá para ligar um socket nele (porta livre qualquer)."""
    familia = socket.AF_INET6 if ":" in host else socket.AF_INET
    try:
        with socket.socket(familia, socket.SOCK_STREAM) as teste:
            teste.bind((host, 0))
    except OSError:
        return False
    return True


def esperar_endereco(
    host: str,
    *,
    limite_s: float,
    intervalo_s: float = 2.0,
    disponivel: Callable[[str], bool] = endereco_disponivel,
    relogio: Callable[[], float] = time.monotonic,
    dormir: Callable[[float], None] = time.sleep,
) -> bool:
    """Espera o IP da escuta existir: depois de um boot, a rede espelhada da WSL pode
    demorar a trazer o endereço da interface, e o Docker sobe o contêiner antes dela."""
    fim = relogio() + limite_s
    while True:
        if disponivel(host):
            return True
        if relogio() >= fim:
            return False
        dormir(min(intervalo_s, max(0.0, fim - relogio())))

Servir = Callable[[ASGIApp, ConfigWorker, Reciclagem], None]


def _servir(app: ASGIApp, config: ConfigWorker, reciclagem: Reciclagem) -> None:
    import uvicorn  # noqa: PLC0415

    # Sem log de acesso do uvicorn: o `RegistroDeAcesso` já registra só metadados.
    servidor = uvicorn.Server(
        uvicorn.Config(
            app, host=config.escuta.host, port=config.escuta.porta, access_log=False, log_level="warning", lifespan="off"
        )
    )

    def encerrar() -> None:
        # Saída graciosa do uvicorn: para de aceitar conexão e termina o que tem (nada,
        # porque a reciclagem só pede a saída sem página em andamento).
        servidor.should_exit = True

    reciclagem.encerrar = encerrar

    async def rodar() -> None:
        vigia = asyncio.create_task(reciclagem.vigiar())
        try:
            await servidor.serve()
        finally:
            vigia.cancel()

    asyncio.run(rodar())


EsperarRede = Callable[[str, float], bool]


def _esperar_rede(host: str, limite_s: float) -> bool:
    return esperar_endereco(host, limite_s=limite_s)


def main(
    ambiente: Mapping[str, str] = os.environ, servir: Servir = _servir, esperar_rede: EsperarRede = _esperar_rede
) -> int:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s %(message)s")
    try:
        config = carregar_worker(ambiente)
    except ErroDeConfiguracao as erro:
        print(f"configuração inválida: {erro}", file=sys.stderr)
        return 2
    try:
        ancora = conferir_pesos(config.pesos_dir, config.pesos_sha256, config.pesos_manifesto)
    except PesosDivergentes as erro:
        print(str(erro), file=sys.stderr)
        return 3
    try:
        espera_rede_s = _numero_positivo(ambiente, "FUAD_OCR_ESPERA_REDE_S", ESPERA_REDE_S)
    except ErroDeConfiguracao as erro:
        print(f"configuração inválida: {erro}", file=sys.stderr)
        return 2
    if not esperar_rede(config.escuta.host, espera_rede_s):
        registro.warning("rede_indisponivel espera_s=%.0f", espera_rede_s)
        return CODIGO_SEM_REDE
    motor = MotorVllm(config.vllm_url, config.modelo, max_tokens=config.max_tokens, prazo_s=config.prazo_s)
    reciclagem = Reciclagem(config.reciclagem)
    app = criar_aplicacao(config, motor, criar_detector(config), pesos_sha256=ancora, reciclagem=reciclagem)
    servir(app, config, reciclagem)
    return CODIGO_RECICLAGEM if reciclagem.reciclando else 0


if __name__ == "__main__":
    sys.exit(main())
