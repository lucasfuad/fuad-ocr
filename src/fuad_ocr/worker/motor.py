"""Cliente do vLLM em loopback: chat com a imagem e `logprobs`.

O pedido segue o README do LightOnOCR: uma mensagem só com a imagem em
`image_url`, sem texto. A resposta traz o markdown e, por token, o `logprob` e os
`bytes` UTF-8 que o `alinhamento` usa. Nenhum erro carrega texto da
resposta do vLLM: só o tipo ou o status.
"""

from __future__ import annotations

import base64
import json
from typing import Any

import httpx

from fuad_ocr.alinhamento import Token

TIMEOUT_DE_CONEXAO_S = 2.0
TIMEOUT_DO_PRONTO_S = 2.0


class MotorIndisponivel(Exception):
    """vLLM fora, ainda subindo ou respondendo `503`."""


class ImagemRecusadaPeloMotor(Exception):
    """O vLLM recusou a imagem (`400`): vira `422 imagem_invalida` no adaptador."""


class FalhaDoMotor(Exception):
    """Outra resposta do vLLM, JSON inválido ou campo ausente; a mensagem é só o status."""


def _tokens(escolha: dict[str, Any]) -> list[Token] | None:
    conteudo = (escolha.get("logprobs") or {}).get("content")
    if not isinstance(conteudo, list):
        return None
    tokens: list[Token] = []
    for entrada in conteudo:
        if not isinstance(entrada, dict):
            return None
        bruto = entrada.get("bytes")
        if isinstance(bruto, list) and all(isinstance(b, int) and 0 <= b < 256 for b in bruto):
            dados = bytes(bruto)
        elif isinstance(entrada.get("token"), str):
            dados = entrada["token"].encode("utf-8")
        else:
            return None
        logprob = entrada.get("logprob")
        valido = isinstance(logprob, (int, float)) and not isinstance(logprob, bool)
        tokens.append(Token(dados, float(logprob) if valido else None))
    return tokens


class MotorVllm:
    def __init__(self, url: str, modelo: str, *, max_tokens: int, prazo_s: float, transporte: httpx.AsyncBaseTransport | None = None):
        self.url = url.rstrip("/")
        self.modelo = modelo
        self.max_tokens = max_tokens
        self.prazo_s = prazo_s
        self.transporte = transporte
        self._cliente: httpx.AsyncClient | None = None

    def _http(self) -> httpx.AsyncClient:
        if self._cliente is None:
            self._cliente = httpx.AsyncClient(
                transport=self.transporte, timeout=httpx.Timeout(self.prazo_s, connect=TIMEOUT_DE_CONEXAO_S)
            )
        return self._cliente

    async def fechar(self) -> None:
        if self._cliente is not None:
            await self._cliente.aclose()
            self._cliente = None

    async def pronto(self) -> bool:
        """`GET /health` do vLLM respondeu 200."""
        try:
            resposta = await self._http().get(f"{self.url}/health", timeout=TIMEOUT_DO_PRONTO_S)
        except httpx.HTTPError:
            return False
        return resposta.status_code == 200

    async def gerar(self, dados: bytes, tipo: str) -> tuple[str, list[Token] | None]:
        """Markdown da página e os tokens com logprob; erros sem conteúdo da resposta."""
        corpo = {
            "model": self.modelo,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {"type": "image_url", "image_url": {"url": f"data:{tipo};base64,{base64.b64encode(dados).decode('ascii')}"}}
                    ],
                }
            ],
            "temperature": 0,
            "max_tokens": self.max_tokens,
            "logprobs": True,
        }
        try:
            resposta = await self._http().post(f"{self.url}/v1/chat/completions", json=corpo)
        except (httpx.ConnectError, httpx.ConnectTimeout, httpx.RemoteProtocolError):
            raise MotorIndisponivel() from None
        except httpx.HTTPError as erro:
            raise FalhaDoMotor(type(erro).__name__) from None
        if resposta.status_code == 503:
            raise MotorIndisponivel()
        if resposta.status_code == 400:
            raise ImagemRecusadaPeloMotor()
        if resposta.status_code != 200:
            raise FalhaDoMotor(f"status={resposta.status_code}")
        try:
            escolha = json.loads(resposta.content)["choices"][0]
            texto = escolha["message"]["content"]
        except (ValueError, KeyError, IndexError, TypeError):
            raise FalhaDoMotor("resposta_fora_do_contrato") from None
        if not isinstance(texto, str):
            raise FalhaDoMotor("resposta_fora_do_contrato")
        return texto, _tokens(escolha)
