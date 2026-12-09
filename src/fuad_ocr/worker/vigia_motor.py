"""Vigia do motor no healthcheck do vLLM.

Roda dentro da imagem oficial do vLLM, montada só leitura em `/vigia/vigia_motor.py`, a
cada `interval` do healthcheck do compose. Só indexador padrão: a imagem não tem o
pacote do fuad-ocr.

1. `GET <url>/health` com 200: zera as falhas seguidas e sai com 0.
2. Falhou (status diferente de 200, recusa ou prazo): soma uma falha e sai com 1.
3. Na `--falhas`-ésima falha seguida, passada a `--carencia-s` desde a subida do processo 1
   e sem pedido em andamento no motor (`vllm:num_requests_running` em `/metrics`; sem
   métricas conta como nenhum), manda SIGTERM ao processo 1 do contêiner. O vLLM sai e o
   Docker o religa pelo `restart: unless-stopped`.

Foi o que faltou de 17 a 30/11/2026: o vLLM ficou de pé, mas inalcançável, e o worker
respondeu `503 motor_indisponivel` por 13 dias até alguém reiniciá-lo à mão.
O registro guarda só contagens; nada de pedido nem de página.
"""

from __future__ import annotations

import argparse
import os
import signal
import sys
import urllib.error
import urllib.request
from collections.abc import Callable
from pathlib import Path

ESTADO = Path("/tmp/vigia-motor-falhas")


def saude_ok(url: str, prazo_s: float) -> bool:
    try:
        with urllib.request.urlopen(f"{url}/health", timeout=prazo_s) as resposta:
            return resposta.status == 200
    except (urllib.error.URLError, OSError, ValueError):
        return False


def em_andamento(url: str, prazo_s: float) -> float:
    """Soma de `vllm:num_requests_running`; sem métricas (motor inalcançável), zero."""
    try:
        with urllib.request.urlopen(f"{url}/metrics", timeout=prazo_s) as resposta:
            texto = resposta.read().decode("utf-8", errors="replace")
    except (urllib.error.URLError, OSError, ValueError):
        return 0.0
    total = 0.0
    for linha in texto.splitlines():
        if linha.startswith("vllm:num_requests_running"):
            try:
                total += float(linha.rsplit(" ", 1)[1])
            except (IndexError, ValueError):
                continue
    return total


def uptime_do_processo_1() -> float:
    """Segundos desde a subida do processo 1 do contêiner (`/proc/1/stat`, campo 22)."""
    try:
        sistema = float(Path("/proc/uptime").read_text().split()[0])
        campos = Path("/proc/1/stat").read_text().rsplit(")", 1)[1].split()
        inicio = int(campos[19]) / os.sysconf("SC_CLK_TCK")
    except (OSError, ValueError, IndexError):
        return 0.0
    return max(sistema - inicio, 0.0)


def _ler(estado: Path) -> int:
    try:
        return int(estado.read_text().strip() or 0)
    except (OSError, ValueError):
        return 0


def _gravar(estado: Path, falhas: int) -> None:
    try:
        estado.write_text(f"{falhas}\n")
    except OSError:
        pass


def main(
    argv: list[str] | None = None,
    *,
    uptime: Callable[[], float] = uptime_do_processo_1,
    matar: Callable[[int, int], None] = os.kill,
) -> int:
    leitor = argparse.ArgumentParser(prog="vigia_motor.py", description="Vigia do motor no healthcheck do vLLM.")
    leitor.add_argument("--url", default="http://127.0.0.2:8000")
    leitor.add_argument("--falhas", type=int, default=3)
    leitor.add_argument("--carencia-s", type=float, default=600.0)
    leitor.add_argument("--prazo-s", type=float, default=5.0)
    leitor.add_argument("--estado", type=Path, default=ESTADO)
    args = leitor.parse_args(argv)
    url = args.url.rstrip("/")

    if saude_ok(url, args.prazo_s):
        _gravar(args.estado, 0)
        return 0
    falhas = _ler(args.estado) + 1
    _gravar(args.estado, falhas)
    if uptime() < args.carencia_s or falhas < args.falhas:
        return 1
    andamento = em_andamento(url, args.prazo_s)
    if andamento > 0:
        print(f"vigia_motor adiada falhas={falhas} em_andamento={andamento:.0f}", flush=True)
        return 1
    print(f"vigia_motor reinicia falhas={falhas}", flush=True)
    _gravar(args.estado, 0)
    matar(1, signal.SIGTERM)
    return 1


if __name__ == "__main__":
    sys.exit(main())
