"""Caso de uso do `POST /v1/ocr`: janela de imagens → worker → resultado por página.

Ordem das recusas: tipo do corpo (415), tamanho declarado (413), vaga livre
(429, antes de ler o corpo), leitura com corte (413), janela (400/413), reserva
da vaga (429). Cada página passa pelo limite de pixels, toma uma vaga e vai ao
worker em `POST /v1/pagina`. A resposta sai antes do prazo do pedido; o que não
foi lido volta `prazo_esgotado`. Nada do conteúdo vai para log ou disco.

O PDF pequeno entra no lugar da janela: depois da parte `pdf`
(400/413) vêm a abertura e a contagem (400/413), a reserva da vaga (429) e a
rasterização numa thread, que entrega cada página em PNG ao laço de eventos;
daí em diante a página segue o mesmo caminho da janela.
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import threading
from collections.abc import Callable
from dataclasses import dataclass
from functools import partial

import httpx
from fastapi import Request
from fastapi.responses import JSONResponse, Response

from fuad_ocr.aplicacao import Aplicacoes, criar_aplicacoes
from fuad_ocr.autenticacao import Identidade
from fuad_ocr.cliente_worker import ClienteWorker
from fuad_ocr.configuracao import Configuracao
from fuad_ocr.erros import ErroGateway, correlacao_do
from fuad_ocr.imagens import verificar_imagem
from fuad_ocr.janela import (
    PaginaRecebida,
    eh_pedido_de_pdf,
    fronteira_do,
    ler_corpo,
    ler_janela,
    ler_pdf,
    recusar_pelo_tamanho_declarado,
    separar_partes,
)
from fuad_ocr.linhas import linhas_da_pagina
from fuad_ocr.pdf import TIPO_DA_PAGINA, contar_paginas, rasterizar
from fuad_ocr.resultado import (
    PaginaLida,
    contar_letras,
    montar_resposta,
    pagina_com_erro,
    pagina_do_texto,
    revisao_dos_pesos,
    totais,
)
from fuad_ocr.saude import ConfigSaude, instalar_saude
from fuad_ocr.vagas import Vagas

ROTA_DO_WORKER = "/v1/pagina"
MARGEM_MAXIMA_S = 2.0
FRACAO_DA_MARGEM = 0.05
_HEX = re.compile(r"[0-9a-f]{32,}")

registro = logging.getLogger("fuad_ocr.ocr")


@dataclass(frozen=True)
class Uso:
    """O que se conta por pedido admitido; nunca conteúdo de página."""

    consumidor: str
    escritorio: str
    totais: dict[str, int]


class _Pedido:
    """Estado de um pedido admitido: vaga reservada e contagem das chamadas ao worker."""

    def __init__(self, consumidor: str):
        self.consumidor = consumidor
        self.reserva_livre = True
        self.enviadas = 0
        self.sem_conexao = 0
        self.modelo: tuple[str, str] | None = None
        self.contagens: dict[int, tuple[int, int, int]] = {}  # número → (letras, linhas, com caixa)


class TratadorJanela:
    def __init__(
        self,
        config: Configuracao,
        cliente: ClienteWorker,
        *,
        registrar_uso: Callable[[Uso], None] | None = None,
    ):
        self.config = config
        self.cliente = cliente
        self.vagas = Vagas(config.vagas_gpu, config.parte_por_consumidor)
        self.registrar_uso = registrar_uso
        self.observar: Callable[[str, list[PaginaLida]], None] | None = None  #
        self.admitir: Callable[[], bool] | None = None  # Handshake do worker
        self.conferir_modelo: Callable[[str, str], bool] | None = None  #
        self._ultimo_modelo: tuple[str | None, str | None] = (None, None)

    def _sem_vaga(self) -> ErroGateway:
        return ErroGateway(429, "capacidade_esgotada", {"Retry-After": str(self.config.retry_after_s)})

    async def __call__(self, pedido: Request, identidade: Identidade) -> Response:
        laco = asyncio.get_running_loop()
        inicio = laco.time()
        prazo_s = getattr(pedido.state, "prazo_s", self.config.prazo_interno_s)
        limite = getattr(pedido.state, "limite", inicio + prazo_s)
        limite_da_resposta = limite - min(MARGEM_MAXIMA_S, FRACAO_DA_MARGEM * prazo_s)
        if self.admitir is not None and not self.admitir():
            raise ErroGateway(503, "motor_indisponivel", {"Retry-After": str(self.config.retry_after_s)})

        fronteira = fronteira_do(pedido.headers.get("content-type", ""))
        recusar_pelo_tamanho_declarado(pedido, self.config.max_bytes_pedido)
        consumidor = identidade.consumidor
        if not self.vagas.ha_vaga(consumidor):
            raise self._sem_vaga()
        corpo = await ler_corpo(pedido, self.config.max_bytes_pedido)
        partes = separar_partes(corpo, fronteira, max_partes=self.config.max_paginas_por_pedido + 1)
        del corpo
        pdf = None
        if eh_pedido_de_pdf(partes):
            pdf = ler_pdf(partes, identidade, max_bytes=self.config.pdf_max_bytes)
            del partes
            total = await asyncio.to_thread(
                contar_paginas, pdf.dados, max_paginas=self.config.pdf_max_paginas, limite=limite_da_resposta
            )
            numeros, escritorio = list(range(1, total + 1)), pdf.escritorio
        else:
            janela = ler_janela(partes, identidade, max_paginas=self.config.max_paginas_por_pedido)
            del partes
            numeros, escritorio = [p.numero for p in janela.paginas], janela.escritorio
        if not self.vagas.tentar(consumidor):
            raise self._sem_vaga()

        estado = _Pedido(consumidor)
        parar = threading.Event()
        if pdf is None:
            tarefas = [laco.create_task(self._ler(pagina, estado, limite_da_resposta)) for pagina in janela.paginas]
        else:
            futuros = [laco.create_future() for _ in numeros]
            tarefas = [
                laco.create_task(self._ler_do_pdf(numero, indice, futuros, estado, limite_da_resposta))
                for indice, numero in enumerate(numeros)
            ]
            self._iniciar_rasterizacao(laco, pdf.dados, futuros, parar, limite_da_resposta)
            del pdf
        desistencia = laco.create_task(_desistencia(pedido))
        pendentes = set(tarefas)
        try:
            while pendentes:
                restante = limite_da_resposta - laco.time()
                if restante <= 0:
                    break
                prontas, _ = await asyncio.wait(
                    pendentes | {desistencia}, timeout=restante, return_when=asyncio.FIRST_COMPLETED
                )
                pendentes -= prontas
                if desistencia in prontas:
                    break
        finally:
            # Também no cancelamento do pedido (prazo externo ou desligamento): nenhuma
            # página fica viva segurando vaga nem é enviada depois do fim do pedido.
            parar.set()
            for tarefa in pendentes:
                tarefa.cancel()
            await asyncio.gather(*pendentes, return_exceptions=True)
            desistencia.cancel()
            if estado.reserva_livre:
                estado.reserva_livre = False
                self.vagas.liberar(consumidor)

        paginas = [self._resultado(tarefa, numero) for tarefa, numero in zip(tarefas, numeros)]
        if estado.enviadas and estado.sem_conexao == estado.enviadas:
            raise ErroGateway(503, "motor_indisponivel", {"Retry-After": str(self.config.retry_after_s)})
        if estado.modelo is not None:
            self._ultimo_modelo = estado.modelo
        _registrar_paginas(correlacao_do(pedido), paginas, estado.contagens)
        self._registrar(Uso(consumidor, escritorio, totais(paginas)))
        self._observar(consumidor, paginas)
        corpo_da_resposta = montar_resposta(
            paginas, estado.modelo or self._ultimo_modelo, int((laco.time() - inicio) * 1000)
        )
        return JSONResponse(corpo_da_resposta)

    def _resultado(self, tarefa: asyncio.Task, numero: int) -> PaginaLida:
        if tarefa.cancelled() or not tarefa.done():
            return pagina_com_erro(numero, "prazo_esgotado", 0)
        if tarefa.exception() is not None:
            registro.warning("falha_do_motor tipo=%s", type(tarefa.exception()).__name__)
            return pagina_com_erro(numero, "falha_do_motor", 0)
        return tarefa.result()

    def _iniciar_rasterizacao(
        self,
        laco: asyncio.AbstractEventLoop,
        dados: bytes,
        futuros: list[asyncio.Future],
        parar: threading.Event,
        limite: float,
    ) -> None:
        """Rasteriza numa thread; cada página chega ao seu `Future` assim que é codificada."""

        def resolver(indice: int, valor: PaginaRecebida | str) -> None:
            if not futuros[indice].done():
                futuros[indice].set_result(valor)

        def entregar(numero: int, png: bytes | None, causa: str | None) -> None:
            valor = PaginaRecebida(numero=numero, tipo=TIPO_DA_PAGINA, dados=png) if png is not None else causa
            try:
                laco.call_soon_threadsafe(resolver, numero - 1, valor or "imagem_invalida")
            except RuntimeError:
                # O laço já fechou (desligamento): a thread para na próxima página.
                parar.set()

        def ao_terminar(execucao: asyncio.Future) -> None:
            if not execucao.cancelled() and execucao.exception() is not None:
                registro.warning("rasterizacao_falhou tipo=%s", type(execucao.exception()).__name__)
            # Página que a thread não entregou (falha inesperada) não fica esperando o prazo.
            for indice in range(len(futuros)):
                resolver(indice, "imagem_invalida")

        execucao = laco.run_in_executor(
            None,
            partial(
                rasterizar,
                dados,
                paginas=len(futuros),
                escala=self.config.pdf_escala,
                max_pixels=self.config.max_pixels_imagem,
                max_lado=self.config.max_lado_imagem,
                limite=limite,
                parar=parar,
                entregar=entregar,
            ),
        )
        execucao.add_done_callback(ao_terminar)

    async def _ler_do_pdf(
        self, numero: int, indice: int, futuros: list[asyncio.Future], estado: _Pedido, limite: float
    ) -> PaginaLida:
        laco = asyncio.get_running_loop()
        inicio = laco.time()
        pagina = await futuros[indice]
        # A lista de futuros vive até o fim do pedido: troca o Future consumido por um vazio,
        # para o PNG desta página sair da memória assim que a leitura dela terminar.
        consumido = laco.create_future()
        consumido.set_result(None)
        futuros[indice] = consumido
        if not isinstance(pagina, PaginaRecebida):
            return pagina_com_erro(numero, pagina, int((laco.time() - inicio) * 1000))
        return await self._ler(pagina, estado, limite, inicio=inicio)

    async def _ler(
        self, pagina: PaginaRecebida, estado: _Pedido, limite: float, *, inicio: float | None = None
    ) -> PaginaLida:
        laco = asyncio.get_running_loop()
        inicio = laco.time() if inicio is None else inicio

        def decorrido() -> int:
            return int((laco.time() - inicio) * 1000)

        causa = verificar_imagem(
            pagina.tipo, pagina.dados, max_pixels=self.config.max_pixels_imagem, max_lado=self.config.max_lado_imagem
        )
        if causa:
            return pagina_com_erro(pagina.numero, causa, decorrido())
        if estado.reserva_livre:
            estado.reserva_livre = False
        else:
            await self.vagas.tomar(estado.consumidor)
        try:
            restante = limite - laco.time()
            if restante <= 0:
                return pagina_com_erro(pagina.numero, "prazo_esgotado", decorrido())
            estado.enviadas += 1
            try:
                resposta = await self.cliente.enviar(
                    ROTA_DO_WORKER,
                    prazo_s=restante,
                    files={"imagem": (f"pagina-{pagina.numero}", pagina.dados, pagina.tipo)},
                )
            except ErroGateway as erro:
                if erro.status == 503:
                    estado.sem_conexao += 1
                    return pagina_com_erro(pagina.numero, "motor_indisponivel", decorrido())
                causa = "prazo_esgotado" if erro.status == 504 else "falha_do_motor"
                return pagina_com_erro(pagina.numero, causa, decorrido())
        finally:
            self.vagas.liberar(estado.consumidor)
        return self._interpretar(pagina.numero, resposta, estado, decorrido())

    def _interpretar(self, numero: int, resposta: httpx.Response, estado: _Pedido, tempo_ms: int) -> PaginaLida:
        """Lê só os campos do contrato; a mensagem do worker nunca é copiada nem registrada."""
        if resposta.status_code == 503:
            return pagina_com_erro(numero, "motor_indisponivel", tempo_ms)
        dados = None
        try:
            dados = json.loads(resposta.content)
        except ValueError:
            pass
        if resposta.status_code == 422 and isinstance(dados, dict) and dados.get("erro") == "imagem_invalida":
            return pagina_com_erro(numero, "imagem_invalida", tempo_ms)
        if resposta.status_code != 200 or not isinstance(dados, dict):
            registro.warning("falha_do_motor status=%d", resposta.status_code)
            return pagina_com_erro(numero, "falha_do_motor", tempo_ms)
        texto, modelo, pesos = dados.get("texto"), dados.get("modelo"), dados.get("pesos_sha256")
        if (
            not isinstance(texto, str)
            or not isinstance(modelo, str)
            or not modelo
            or not isinstance(pesos, str)
            or not _HEX.fullmatch(pesos.lower())
        ):
            registro.warning("falha_do_motor status=%d resposta_fora_do_contrato", resposta.status_code)
            return pagina_com_erro(numero, "falha_do_motor", tempo_ms)
        if self.conferir_modelo is not None and not self.conferir_modelo(modelo, pesos.lower()):
            registro.warning("falha_do_motor motor_divergente")
            return pagina_com_erro(numero, "falha_do_motor", tempo_ms)
        estado.modelo = (modelo, revisao_dos_pesos(pesos.lower()))
        linhas = _linhas_seguras(texto, dados.get("linhas"))
        com_caixa = sum(1 for linha in linhas if linha["caixa"] is not None)
        estado.contagens[numero] = (contar_letras(texto), len(linhas), com_caixa)
        return pagina_do_texto(numero, texto, tempo_ms, linhas)

    def _registrar(self, uso: Uso) -> None:
        if self.registrar_uso is None:
            return
        try:
            self.registrar_uso(uso)
        except Exception as erro:  # noqa: BLE001 — o contador não derruba a resposta
            registro.warning("registro_de_uso_falhou tipo=%s", type(erro).__name__)


    def _observar(self, consumidor: str, paginas: list[PaginaLida]) -> None:
        if self.observar is None:
            return
        try:
            self.observar(consumidor, paginas)
        except Exception as erro:  # noqa: BLE001 — métrica e saúde não derrubam a resposta
            registro.warning("observacao_falhou tipo=%s", type(erro).__name__)


def _registrar_paginas(
    correlacao: str, paginas: list[PaginaLida], contagens: dict[int, tuple[int, int, int]]
) -> None:
    """Uma linha de log por página, só com contagens: nunca texto, linha nem caixa da página.

    As contagens são da leitura do worker, antes da régua, e por isso também valem para
    a página `sem_texto_util`; página que não teve leitura sai com zeros.
    """
    for pagina in paginas:
        letras, linhas, com_caixa = contagens.get(pagina.numero, (0, 0, 0))
        registro.info(
            "pagina correlacao=%s numero=%d estado=%s letras=%d linhas=%d linhas_com_caixa=%d",
            correlacao,
            pagina.numero,
            pagina.estado,
            letras,
            linhas,
            com_caixa,
        )


def _linhas_seguras(texto: str, bruto: object) -> list[dict]:
    """Linhas do worker em UTF-16; um erro aqui deixa a página `ok` sem linhas."""
    try:
        return linhas_da_pagina(texto, bruto)
    except Exception as erro:  # noqa: BLE001 — as linhas não derrubam a página (PR-003)
        registro.warning("linhas_descartadas tipo=%s", type(erro).__name__)
        return []


async def _desistencia(pedido: Request) -> None:
    """Termina quando o consumidor fecha a conexão depois de mandar o corpo."""
    while True:
        mensagem = await pedido.receive()
        if mensagem["type"] == "http.disconnect":
            return


def criar_tratador_ocr(
    config: Configuracao, cliente: ClienteWorker, *, registrar_uso: Callable[[Uso], None] | None = None
) -> TratadorJanela:
    return TratadorJanela(config, cliente, registrar_uso=registrar_uso)


def criar_gateway(
    config: Configuracao,
    *,
    cliente_painel: httpx.AsyncClient | None = None,
    registrar_uso: Callable[[Uso], None] | None = None,
    transporte_worker: httpx.AsyncBaseTransport | None = None,
    saude: ConfigSaude | None = None,
    transporte_alerta: httpx.AsyncBaseTransport | None = None,
    relator=None,
    fila_de_uso=None,
) -> Aplicacoes:
    """As duas aplicações com um só tratador: as vagas da GPU valem para as duas entradas.

    `instalar_saude` liga `/health`, `/metrics`, o canário e o alerta.
    """
    cliente = ClienteWorker(
        config.worker_url,
        config.worker_segredo,
        timeout_conexao_s=config.worker_timeout_conexao_s,
        transporte=transporte_worker,
    )
    tratador = criar_tratador_ocr(config, cliente, registrar_uso=registrar_uso)
    apps = criar_aplicacoes(config, cliente_painel=cliente_painel, tratador_ocr=tratador)
    instalar_saude(
        apps,
        cliente,
        tratador,
        saude or ConfigSaude(),
        transporte_alerta=transporte_alerta,
        relator=relator,
        fila_de_uso=fila_de_uso,
    )
    return apps
