"""Semáforo das vagas da GPU: no máximo N páginas no worker e uma parte por consumidor.

Não há fila (regra do projeto): a admissão só passa com pelo menos uma vaga
livre para o consumidor; as páginas seguintes do mesmo pedido esperam as vagas
se liberarem, dentro do prazo do pedido.
"""

from __future__ import annotations

import asyncio
import math
from collections import Counter


class Vagas:
    def __init__(self, total: int, parte_por_consumidor: float):
        self.total = total
        self.parte = max(1, math.floor(total * parte_por_consumidor))
        self._em_uso: Counter[str] = Counter()
        self._esperas: set[asyncio.Event] = set()

    @property
    def em_uso_total(self) -> int:
        return sum(self._em_uso.values())

    def em_uso(self, consumidor: str) -> int:
        return self._em_uso[consumidor]

    def por_consumidor(self) -> dict[str, int]:
        return dict(self._em_uso)

    def livres_para(self, consumidor: str) -> int:
        return max(0, min(self.total - self.em_uso_total, self.parte - self._em_uso[consumidor]))

    def ha_vaga(self, consumidor: str) -> bool:
        return self.livres_para(consumidor) > 0

    def tentar(self, consumidor: str) -> bool:
        """Toma uma vaga sem esperar; `False` quando o consumidor ou a GPU estão cheios."""
        if not self.ha_vaga(consumidor):
            return False
        self._em_uso[consumidor] += 1
        return True

    def tentar_sem_furar_fila(self, consumidor: str) -> bool:
        """Como `tentar`, mas recusa enquanto alguma página espera vaga."""
        if self._esperas:
            return False
        return self.tentar(consumidor)

    async def tomar(self, consumidor: str) -> None:
        """Espera uma vaga para o consumidor; o cancelamento pela tarefa não deixa vaga presa."""
        while not self.ha_vaga(consumidor):
            aviso = asyncio.Event()
            self._esperas.add(aviso)
            try:
                await aviso.wait()
            finally:
                self._esperas.discard(aviso)
        self._em_uso[consumidor] += 1

    def liberar(self, consumidor: str) -> None:
        if self._em_uso[consumidor] <= 0:
            return
        self._em_uso[consumidor] -= 1
        if not self._em_uso[consumidor]:
            del self._em_uso[consumidor]
        for aviso in list(self._esperas):
            aviso.set()
