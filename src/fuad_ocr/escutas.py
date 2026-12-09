"""As duas escutas do gateway no mesmo processo, cada uma num `uvicorn.Server` próprio.

A escuta interna aceita um IP ou uma faixa CIDR de uma rede interna de contêineres,
resolvida para o endereço local do contêiner nessa faixa. Assim ela não escuta na
rede por onde o proxy reverso público chega.
"""

from __future__ import annotations

import asyncio
import contextlib
import ipaddress
import signal
import socket
import struct
from collections.abc import Iterable

import uvicorn

from fuad_ocr.aplicacao import Aplicacoes
from fuad_ocr.configuracao import Configuracao, Escuta


def resolver_host(host: str, locais: Iterable[str]) -> str:
    """IP local em que a escuta deve subir; `ValueError` se a faixa não tiver endereço local."""
    if "/" not in host:
        return host
    rede = ipaddress.ip_network(host, strict=True)
    for endereco in locais:
        try:
            if ipaddress.ip_address(endereco) in rede:
                return endereco
        except ValueError:
            continue
    raise ValueError("FUAD_OCR_ESCUTA")


def enderecos_locais() -> list[str]:
    """IPv4 das interfaces do contêiner (Linux); fora do Linux, os do nome da máquina."""
    enderecos: list[str] = []
    try:
        import fcntl

        siocgifaddr = 0x8915
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            for _, nome in socket.if_nameindex():
                with contextlib.suppress(OSError):
                    pedido = struct.pack("256s", nome.encode()[:15])
                    enderecos.append(socket.inet_ntoa(fcntl.ioctl(s.fileno(), siocgifaddr, pedido)[20:24]))
    except (ImportError, OSError):
        pass
    if not enderecos:
        with contextlib.suppress(OSError):
            enderecos = [info[4][0] for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET)]
    return enderecos


class _Servidor(uvicorn.Server):
    """Os sinais são tratados uma vez para as duas escutas, em `servir`."""

    @contextlib.contextmanager
    def capture_signals(self):
        yield


def _servidor(app, escuta: Escuta, host: str) -> _Servidor:
    return _Servidor(
        uvicorn.Config(
            app,
            host=host,
            port=escuta.porta,
            proxy_headers=False,
            server_header=False,
            access_log=False,
            log_config=None,
        )
    )


async def servir(config: Configuracao, apps: Aplicacoes) -> None:
    locais = enderecos_locais()
    interna = _servidor(apps.interna, config.escuta_interna, resolver_host(config.escuta_interna.host, locais))
    publica = _servidor(apps.publica, config.escuta_publica, resolver_host(config.escuta_publica.host, locais))
    laco = asyncio.get_running_loop()
    for sinal in (signal.SIGTERM, signal.SIGINT):
        with contextlib.suppress(NotImplementedError):
            laco.add_signal_handler(sinal, lambda: [setattr(s, "should_exit", True) for s in (interna, publica)])
    await asyncio.gather(interna.serve(), publica.serve())
