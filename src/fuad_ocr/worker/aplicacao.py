"""Adaptador do worker: `POST /v1/pagina`, só para o gateway.

Ordem das recusas: origem (`403 origem_recusada`, no ASGI, antes de
ler cabeçalho de autenticação ou corpo) → segredo do canal (`401 segredo_invalido`, em
tempo constante) → vLLM pronto (`503 motor_indisponivel`) → corpo com corte
(`413`/`415`/`400`) → imagem pelo cabeçalho (`422 imagem_invalida`) → página em branco
 → vaga do processo →
`alinhamento.ler_pagina_com_linhas` com o vLLM e o detector.

Depois do vLLM pronto, a página passa pela reciclagem: com a saída já
pedida ou a memória crítica, leva `503 motor_indisponivel` antes de o corpo ser lido;
admitida, conta como em andamento até a resposta, e a saída do processo espera por ela.

A página existe só em memória: o multipart é separado pelo parser do gateway, sem
arquivo temporário, e o registro guarda só metadados (`RegistroDeAcesso`).
"""

from __future__ import annotations

import asyncio
import hmac
import ipaddress
import json
import logging
import uuid

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from starlette.types import ASGIApp, Receive, Scope, Send

from fuad_ocr.alinhamento import ConfigDetector, ler_pagina_com_linhas
from fuad_ocr.erros import MENSAGENS, ErroGateway, instalar_tratadores
from fuad_ocr.imagens import TIPOS_ACEITOS, dimensoes, verificar_imagem
from fuad_ocr.janela import fronteira_do, ler_corpo, separar_partes
from fuad_ocr.registro import RegistroDeAcesso
from fuad_ocr.worker.configuracao import ConfigWorker
from fuad_ocr.worker.detector import Detectar
from fuad_ocr.worker.motor import FalhaDoMotor, ImagemRecusadaPeloMotor, MotorIndisponivel, MotorVllm
from fuad_ocr.worker.pagina_em_branco import em_branco
from fuad_ocr.worker.reciclagem import ConfigReciclagem, Reciclagem

registro = logging.getLogger("fuad_ocr.worker")
RETRY_AFTER_S = "30"
DETECTOR_DESLIGADO = ConfigDetector(ligado=False)
RECICLAGEM_DESLIGADA = ConfigReciclagem(paginas=0, memoria=0.0)


def _mesmo_endereco(host: str | None, gateway: str) -> bool:
    if not host:
        return False
    try:
        endereco = ipaddress.ip_address(host)
    except ValueError:
        return False
    if isinstance(endereco, ipaddress.IPv6Address) and endereco.ipv4_mapped is not None:
        endereco = endereco.ipv4_mapped
    return str(endereco) == gateway


class OrigemDoGateway:
    """ASGI externo: só o endereço do gateway passa; os outros levam `403` sem ler nada."""

    def __init__(self, app: ASGIApp, gateway: str):
        self.app = app
        self.gateway = gateway

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] == "http":
            cliente = scope.get("client")
            if not _mesmo_endereco(cliente[0] if cliente else None, self.gateway):
                registro.warning("origem_recusada metodo=%s", scope.get("method", "-"))
                corpo = json.dumps(
                    {"erro": "origem_recusada", "mensagem": MENSAGENS["origem_recusada"], "correlacao": uuid.uuid4().hex}
                ).encode()
                await send(
                    {
                        "type": "http.response.start",
                        "status": 403,
                        "headers": [(b"content-type", b"application/json"), (b"content-length", str(len(corpo)).encode())],
                    }
                )
                await send({"type": "http.response.body", "body": corpo})
                return
        await self.app(scope, receive, send)


def criar_aplicacao(
    config: ConfigWorker,
    motor: MotorVllm,
    detectar: Detectar | None = None,
    *,
    pesos_sha256: str,
    reciclagem: Reciclagem | None = None,
) -> ASGIApp:
    """Sem `reciclagem`, ela fica desligada: só o `__main__` sabe encerrar o servidor."""
    reciclagem = reciclagem or Reciclagem(RECICLAGEM_DESLIGADA)
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    instalar_tratadores(app)
    esperado = f"Bearer {config.segredo}".encode()
    vagas = asyncio.Semaphore(config.vagas)
    estado = {"pronto": False}
    config_do_detector = config.detector if detectar is not None else DETECTOR_DESLIGADO

    async def exigir_pronto() -> None:
        if not estado["pronto"]:
            estado["pronto"] = await motor.pronto()
        if not estado["pronto"]:
            raise ErroGateway(503, "motor_indisponivel", {"Retry-After": RETRY_AFTER_S})

    def exigir_segredo(pedido: Request) -> None:
        cabecalho = pedido.headers.get("authorization", "").encode("latin-1", errors="replace")
        if not hmac.compare_digest(cabecalho, esperado):
            raise ErroGateway(401, "segredo_invalido")

    @app.get("/v1/saude")
    async def saude(pedido: Request):
        """Sonda do gateway: só o `GET /health` do vLLM, sem tocar a GPU."""
        exigir_segredo(pedido)
        estado["pronto"] = await motor.pronto()
        if not estado["pronto"]:
            raise ErroGateway(503, "motor_indisponivel", {"Retry-After": RETRY_AFTER_S})
        return {"pronto": True, "modelo": config.modelo, "pesos_sha256": pesos_sha256}

    @app.post("/v1/pagina")
    async def pagina(pedido: Request):
        exigir_segredo(pedido)
        await exigir_pronto()
        if not reciclagem.admitir():
            raise ErroGateway(503, "motor_indisponivel", {"Retry-After": RETRY_AFTER_S})
        try:
            return await processar(pedido)
        finally:
            reciclagem.concluir()

    async def processar(pedido: Request):
        fronteira = fronteira_do(pedido.headers.get("content-type", ""))
        corpo = await ler_corpo(pedido, config.max_bytes)
        try:
            partes = separar_partes(corpo, fronteira, max_partes=2)
        except ErroGateway as erro:
            if erro.codigo == "limite_paginas":  # mais de uma parte: não é uma página
                raise ErroGateway(400, "pedido_invalido", extras={"campo": "imagem"}) from None
            raise
        del corpo
        if len(partes) != 1 or partes[0].nome != "imagem":
            raise ErroGateway(400, "pedido_invalido", extras={"campo": "imagem"})
        tipo, dados = partes[0].tipo or "", partes[0].dados
        if tipo not in TIPOS_ACEITOS or verificar_imagem(tipo, dados, max_pixels=config.max_pixels, max_lado=config.max_lado):
            raise ErroGateway(422, "imagem_invalida")
        largura, altura = dimensoes(tipo, dados)
        if config.branco_ligado and await asyncio.to_thread(em_branco, dados):
            # da Sem tinta, nem o vLLM nem o detector; o texto vazio vira
            # `sem_texto_util` no gateway pela régua das 100 letras.
            registro.info("pagina_em_branco")
            return JSONResponse({"texto": "", "modelo": config.modelo, "pesos_sha256": pesos_sha256, "linhas": []})

        async def gerar():
            return await motor.gerar(dados, tipo)

        async def detectar_na_thread():
            return await asyncio.to_thread(detectar, dados)

        async with vagas:
            try:
                lida = await ler_pagina_com_linhas(
                    gerar, detectar_na_thread, largura=largura, altura=altura, config=config_do_detector
                )
            except MotorIndisponivel:
                estado["pronto"] = False
                raise ErroGateway(503, "motor_indisponivel", {"Retry-After": RETRY_AFTER_S}) from None
            except ImagemRecusadaPeloMotor:
                raise ErroGateway(422, "imagem_invalida") from None
            except FalhaDoMotor as erro:
                registro.warning("falha_do_motor motivo=%s", erro)
                raise ErroGateway(502, "falha_do_motor") from None
        return JSONResponse(
            {"texto": lida.texto, "modelo": config.modelo, "pesos_sha256": pesos_sha256, "linhas": lida.linhas}
        )

    return OrigemDoGateway(RegistroDeAcesso(app), config.gateway)
