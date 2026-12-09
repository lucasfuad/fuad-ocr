"""Serviço `preparo` do compose do worker.

Roda uma vez antes do vLLM e do adaptador (`service_completed_successfully`): confere os
pesos contra a âncora e a memória livre da GPU contra a fração que o vLLM vai pedir.

Códigos de saída: 0 pronto; 2 configuração inválida; 3 `pesos_divergentes`;
4 `memoria_gpu_insuficiente`; 5 `gpu_indisponivel` (o `nvidia-smi` falhou).
"""

from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Callable, Mapping

from fuad_ocr.configuracao import ErroDeConfiguracao
from fuad_ocr.worker.configuracao import ler_fracao_da_gpu, ler_pesos
from fuad_ocr.worker.gpu import COMANDO, MemoriaGpuInsuficiente, SaidaIlegivel, conferir_memoria
from fuad_ocr.worker.pesos import PesosDivergentes, conferir_pesos

Executar = Callable[[list[str]], tuple[int, str]]


def _executar(argv: list[str]) -> tuple[int, str]:
    try:
        resultado = subprocess.run(argv, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.TimeoutExpired):
        return 127, ""
    return resultado.returncode, resultado.stdout


def _erro(texto: str) -> None:
    print(texto, file=sys.stderr)


def main(
    ambiente: Mapping[str, str] = os.environ,
    executar: Executar = _executar,
    escrever: Callable[[str], None] = _erro,
) -> int:
    try:
        pesos = ler_pesos(ambiente)
        fracao = ler_fracao_da_gpu(ambiente)
    except ErroDeConfiguracao as erro:
        escrever(f"configuração inválida: {erro}")
        return 2
    try:
        conferir_pesos(pesos.diretorio, pesos.ancora, pesos.manifesto)
    except PesosDivergentes as erro:
        escrever(str(erro))
        return 3
    codigo, saida = executar(list(COMANDO))
    if codigo != 0:
        escrever(f"gpu_indisponivel codigo={codigo}")
        return 5
    try:
        livre, necessaria = conferir_memoria(saida, fracao)
    except MemoriaGpuInsuficiente as erro:
        escrever(str(erro))
        return 4
    except SaidaIlegivel:
        escrever("gpu_indisponivel saida_ilegivel")
        return 5
    escrever(f"preparo ok pesos={pesos.ancora[:12]} gpu_livre_mib={livre} necessaria_mib={necessaria}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
