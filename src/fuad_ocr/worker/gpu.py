"""Memória da GPU na subida, pela saída do `nvidia-smi`.

O vLLM reserva `--gpu-memory-utilization` × memória total da placa. Se outro processo
já ocupa parte dela, o worker não sobe meio de pé: o `preparo` termina com
`memoria_gpu_insuficiente` antes de o vLLM e o adaptador subirem.
"""

from __future__ import annotations

import math

COMANDO = ["nvidia-smi", "--query-gpu=memory.total,memory.used", "--format=csv,noheader,nounits"]


class MemoriaGpuInsuficiente(Exception):
    def __init__(self, livre_mib: int, necessaria_mib: int):
        super().__init__(f"memoria_gpu_insuficiente livre_mib={livre_mib} necessaria_mib={necessaria_mib}")
        self.livre_mib = livre_mib
        self.necessaria_mib = necessaria_mib


class SaidaIlegivel(ValueError):
    """A saída do `nvidia-smi` não traz `total, usada` em MiB."""


def ler_memoria(saida: str) -> tuple[int, int]:
    """(total, usada) em MiB da primeira GPU listada."""
    for linha in saida.splitlines():
        if not linha.strip():
            continue
        partes = [p.strip() for p in linha.split(",")]
        if len(partes) != 2 or not all(p.isdigit() for p in partes):
            raise SaidaIlegivel(linha)
        total, usada = int(partes[0]), int(partes[1])
        if total <= 0 or usada > total:
            raise SaidaIlegivel(linha)
        return total, usada
    raise SaidaIlegivel("vazia")


def conferir_memoria(saida: str, fracao: float) -> tuple[int, int]:
    """(livre, necessária) em MiB; `MemoriaGpuInsuficiente` se a livre não cobre a fração pedida."""
    total, usada = ler_memoria(saida)
    livre, necessaria = total - usada, math.ceil(total * fracao)
    if livre < necessaria:
        raise MemoriaGpuInsuficiente(livre, necessaria)
    return livre, necessaria
