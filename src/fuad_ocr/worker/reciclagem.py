"""Reciclagem do adaptador do worker.

O detector PP-OCRv6 na CPU e o alocador do processo acumulam memória página a página,
e o adaptador chegou ao limite do contêiner (3 GiB) três vezes entre 11 e 17/11/2026.
Um OOM derruba todas as páginas em andamento; a reciclagem troca isso por uma saída
combinada, sempre com o worker parado:

1. a cada página concluída, e a cada `intervalo_s` pela vigia, o adaptador confere o
   número de páginas desde a subida e a fração do limite do cgroup em memória que não
   se recupera (`anon` + `shmem`, sem o cache de arquivo);
2. chegando a `paginas` (N) ou a `memoria`, a reciclagem fica **pendente**: nada muda
   para quem chama, as páginas continuam entrando;
3. pendente, o processo sai só quando **nenhuma página está em andamento** e nenhuma
   chegou nem acabou nos últimos `ocioso_s` segundos;
4. chegando a `memoria_critica`, a pendência passa a recusar página nova com
   `503 motor_indisponivel` (o gateway já trata como worker fora) e o processo sai
   assim que as páginas em andamento acabam, sem esperar a ociosidade;
5. a saída é graciosa (o servidor para de aceitar e termina o que tem) e usa o código
   `CODIGO_RECICLAGEM`; o Docker religa o contêiner pela política `unless-stopped`.

Nenhuma página em andamento é interrompida: a saída só é pedida com `em_andamento == 0`,
na mesma volta do laço de eventos em que a página nova passaria a ser recusada.
O registro guarda só o motivo, a contagem e a fração da memória.
"""

from __future__ import annotations

import asyncio
import logging
import math
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path

from fuad_ocr.configuracao import ErroDeConfiguracao

registro = logging.getLogger("fuad_ocr.worker.reciclagem")

CGROUP = Path("/sys/fs/cgroup")

# Padrões medidos em 30/11/2026 no notebook: o adaptador sobe com
# ~240 MiB, passa de 1 GiB nas primeiras dezenas de páginas e chegou ao limite de 3 GiB
# depois de 481, 789 e 3.522 páginas, conforme o tamanho e a simultaneidade dos picos.
PAGINAS = 300
MEMORIA = 0.70
MEMORIA_CRITICA = 0.85
OCIOSO_S = 30.0
INTERVALO_S = 5.0


@dataclass(frozen=True)
class ConfigReciclagem:
    paginas: int = PAGINAS  # 0 desliga o critério por páginas
    memoria: float = MEMORIA  # fração do limite do cgroup; 0 desliga os dois critérios de memória
    memoria_critica: float = MEMORIA_CRITICA
    ocioso_s: float = OCIOSO_S
    intervalo_s: float = INTERVALO_S


def _inteiro_ou_zero(ambiente: Mapping[str, str], nome: str, padrao: int) -> int:
    bruto = (ambiente.get(nome) or "").strip()
    if not bruto:
        return padrao
    if not bruto.isdigit():
        raise ErroDeConfiguracao(nome)
    return int(bruto)


def _fracao_ou_zero(ambiente: Mapping[str, str], nome: str, padrao: float) -> float:
    bruto = (ambiente.get(nome) or "").strip()
    if not bruto:
        return padrao
    try:
        valor = float(bruto)
    except ValueError:
        raise ErroDeConfiguracao(nome) from None
    if not math.isfinite(valor) or not 0 <= valor < 1:
        raise ErroDeConfiguracao(nome)
    return valor


def _segundos(ambiente: Mapping[str, str], nome: str, padrao: float) -> float:
    bruto = (ambiente.get(nome) or "").strip()
    if not bruto:
        return padrao
    try:
        valor = float(bruto)
    except ValueError:
        raise ErroDeConfiguracao(nome) from None
    if not math.isfinite(valor) or valor <= 0:
        raise ErroDeConfiguracao(nome)
    return valor


def carregar_reciclagem(ambiente: Mapping[str, str]) -> ConfigReciclagem:
    """Lê `FUAD_OCR_RECICLAR_*`; valor inválido impede a subida citando só o nome."""
    memoria = _fracao_ou_zero(ambiente, "FUAD_OCR_RECICLAR_MEMORIA", MEMORIA)
    critica = _fracao_ou_zero(ambiente, "FUAD_OCR_RECICLAR_MEMORIA_CRITICA", MEMORIA_CRITICA)
    if memoria and critica < memoria:
        raise ErroDeConfiguracao("FUAD_OCR_RECICLAR_MEMORIA_CRITICA")
    return ConfigReciclagem(
        paginas=_inteiro_ou_zero(ambiente, "FUAD_OCR_RECICLAR_PAGINAS", PAGINAS),
        memoria=memoria,
        memoria_critica=critica,
        ocioso_s=_segundos(ambiente, "FUAD_OCR_RECICLAR_OCIOSO_S", OCIOSO_S),
        intervalo_s=_segundos(ambiente, "FUAD_OCR_RECICLAR_INTERVALO_S", INTERVALO_S),
    )


def fracao_da_memoria(raiz: Path = CGROUP) -> float | None:
    """Fração do limite do cgroup v2 em memória que não se recupera: `anon` + `shmem` de `memory.stat`.

    O cache de arquivo fica de fora, ativo ou inativo: o kernel o devolve antes do OOM.
    Na subida, o hash dos pesos enche o cache *ativo*, e a conta antiga (`memory.current`
    menos `inactive_file`) leu 0,71 com 0 páginas no notebook (30/11/2026).
    `None` quando não há limite (`max`) ou os arquivos não existem ou não se leem: aí os
    critérios de memória ficam sem efeito e vale só o de páginas.
    """
    try:
        maximo = (raiz / "memory.max").read_text().strip()
        if maximo == "max":
            return None
        limite = int(maximo)
        campos: dict[str, int] = {}
        for linha in (raiz / "memory.stat").read_text().splitlines():
            chave, _, valor = linha.partition(" ")
            if chave in ("anon", "shmem"):
                campos[chave] = int(valor)
    except (OSError, ValueError):
        return None
    if limite <= 0 or "anon" not in campos:
        return None
    return (campos["anon"] + campos.get("shmem", 0)) / limite


class Reciclagem:
    """Contagem de páginas, pendência e saída combinada do adaptador.

    `admitir` e `concluir` cercam cada página; `avaliar` decide e roda também pela
    `vigiar`. Tudo acontece no laço de eventos do adaptador, sem trava.
    """

    def __init__(
        self,
        config: ConfigReciclagem,
        *,
        medir_memoria: Callable[[], float | None] = fracao_da_memoria,
        encerrar: Callable[[], None] | None = None,
        relogio: Callable[[], float] = time.monotonic,
    ) -> None:
        self.config = config
        self.medir_memoria = medir_memoria
        self.encerrar = encerrar
        self.relogio = relogio
        self.paginas = 0
        self.em_andamento = 0
        self.pendente: str | None = None
        self.reciclando = False
        self.memoria: float | None = None
        self._ultimo_movimento = relogio()

    # Pedido -------------------------------------------------------------------------

    def admitir(self) -> bool:
        """Na entrada da página: `False` = recusar com `503` (saindo ou memória crítica)."""
        if self.reciclando or self.pendente == "memoria_critica":
            return False
        self.em_andamento += 1
        self._ultimo_movimento = self.relogio()
        return True

    def concluir(self) -> None:
        """Na saída da página admitida, com qualquer resultado."""
        self.em_andamento -= 1
        self.paginas += 1
        self._ultimo_movimento = self.relogio()
        self.avaliar()

    # Decisão ------------------------------------------------------------------------

    def _marcar(self, motivo: str) -> None:
        if self.pendente == motivo or self.pendente == "memoria_critica":
            return
        self.pendente = motivo
        registro.warning(
            "reciclagem_pendente motivo=%s paginas=%d memoria=%s", motivo, self.paginas, self._memoria_no_log()
        )

    def _memoria_no_log(self) -> str:
        return "-" if self.memoria is None else f"{self.memoria:.2f}"

    def avaliar(self) -> None:
        if self.reciclando:
            return
        config = self.config
        if config.memoria:
            self.memoria = self.medir_memoria()
            if self.memoria is not None:
                if self.memoria >= config.memoria_critica:
                    self._marcar("memoria_critica")
                elif self.memoria >= config.memoria:
                    self._marcar("memoria")
        if config.paginas and self.paginas >= config.paginas and self.pendente is None:
            self._marcar("paginas")
        if self.pendente is None or self.em_andamento:
            return
        quieto = self.relogio() - self._ultimo_movimento
        if self.pendente == "memoria_critica" or quieto >= config.ocioso_s:
            self.reciclar(self.pendente)

    def reciclar(self, motivo: str) -> None:
        """Pede a saída uma vez; depois disso toda página nova leva `503`."""
        if self.reciclando:
            return
        self.reciclando = True
        registro.warning("reciclagem motivo=%s paginas=%d memoria=%s", motivo, self.paginas, self._memoria_no_log())
        if self.encerrar is not None:
            self.encerrar()

    async def vigiar(self) -> None:
        """Avalia a cada `intervalo_s`, para a ociosidade e a memória valerem sem pedido novo."""
        while not self.reciclando:
            await asyncio.sleep(self.config.intervalo_s)
            self.avaliar()
