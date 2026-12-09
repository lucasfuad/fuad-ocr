"""A suíte comum do gateway roda sem GPU e sem indexadors de GPU."""

import subprocess
import sys


def test_suite_comum_roda_sem_gpu():
    codigo = (
        "import sys, fuad_ocr.aplicacao, fuad_ocr.escutas, fuad_ocr.cliente_worker;"
        "pesadas = {'torch', 'vllm', 'pynvml', 'cuda'} & set(sys.modules);"
        "sys.exit(1 if pesadas else 0)"
    )
    resultado = subprocess.run([sys.executable, "-c", codigo], capture_output=True, text=True)
    assert resultado.returncode == 0, resultado.stderr
