"""Fixtures comuns: Painel SSO falso, licenças assinadas e aplicações do gateway."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from typing import Any

import httpx
import jwt
import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey
from jwt.algorithms import OKPAlgorithm

EMISSOR = "https://sso.example.com"
URL_LICENCA = "https://sso.example.com/v1/license"
URL_JWKS = "https://sso.example.com/v1/.well-known/jwks.json"
KID = "chave-teste-1"

TOKEN_INDEXADOR = "focr_" + "b" * 40
TOKEN_PESQUISA = "focr_" + "d" * 40


@dataclass
class PainelFalso:
    """Painel SSO em memória: licença por token da pessoa e JWKS com uma chave Ed25519."""

    chave: Ed25519PrivateKey = field(default_factory=Ed25519PrivateKey.generate)
    licencas: dict[str, str] = field(default_factory=dict)
    fora_do_ar: bool = False
    chamadas_licenca: int = 0
    chamadas_jwks: int = 0

    def jwks(self) -> dict[str, Any]:
        publica = json.loads(OKPAlgorithm.to_jwk(self.chave.public_key()))
        publica.update({"kid": KID, "alg": "EdDSA", "use": "sig"})
        return {"keys": [publica]}

    def emitir(self, token_pessoa: str, **claims: Any) -> str:
        """Registra a licença que o Painel devolve para o token da pessoa."""
        agora = int(time.time())
        corpo = {
            "iss": EMISSOR,
            "iat": agora,
            "exp": agora + 86400,
            "contaId": "escritorio-teste",
            "planoId": "plano-teste",
            "status": "ativa",
            "assentos": 3,
            "features": ["web", "ocr"],
            "instalacaoId": "instalacao-1",
        }
        corpo.update(claims)
        corpo = {k: v for k, v in corpo.items() if v is not None}
        licenca = jwt.encode(corpo, self.chave, algorithm="EdDSA", headers={"kid": KID})
        self.licencas[token_pessoa] = licenca
        return licenca

    def transporte(self) -> httpx.MockTransport:
        def responder(pedido: httpx.Request) -> httpx.Response:
            if self.fora_do_ar:
                raise httpx.ConnectError("Painel fora do ar", request=pedido)
            if str(pedido.url) == URL_JWKS:
                self.chamadas_jwks += 1
                return httpx.Response(200, json=self.jwks())
            if str(pedido.url) == URL_LICENCA:
                self.chamadas_licenca += 1
                token = pedido.headers.get("authorization", "").removeprefix("Bearer ")
                if token not in self.licencas:
                    return httpx.Response(401, json={"message": "Unauthenticated."})
                return httpx.Response(200, json={"licenseToken": self.licencas[token]})
            return httpx.Response(404)

        return httpx.MockTransport(responder)


def ambiente_base(**extra: str) -> dict[str, str]:
    """Variáveis mínimas válidas de um gateway de homologação."""
    base = {
        "FUAD_OCR_AMBIENTE": "homologacao",
        "FUAD_OCR_ESCUTA": "127.0.0.1:8080",
        "FUAD_OCR_ESCUTA_PUBLICA": "127.0.0.1:8081",
        "FUAD_OCR_CONSUMIDORES": json.dumps(
            {"indexador": {"token": TOKEN_INDEXADOR, "nome": "Indexador"}, "pesquisa": {"token": TOKEN_PESQUISA, "nome": "Pesquisa"}}
        ),
        "FUAD_OCR_HOST_PUBLICO": "ocr.staging.example.com",
        "FUAD_OCR_WORKER_URL": "http://192.0.2.2:8100",
        "FUAD_OCR_WORKER_SEGREDO": "segredo-do-canal-" + "s" * 32,
        "FUAD_OCR_PAINEL_LICENCA_URL": URL_LICENCA,
        "FUAD_OCR_PAINEL_JWKS_URL": URL_JWKS,
        "FUAD_OCR_PAINEL_EMISSOR": EMISSOR,
    }
    base.update(extra)
    return base


@pytest.fixture
def painel() -> PainelFalso:
    return PainelFalso()


@pytest.fixture
def montar(painel: PainelFalso):
    """Monta as duas aplicações do gateway com o Painel falso e devolve clientes httpx."""
    from fuad_ocr.aplicacao import criar_aplicacoes
    from fuad_ocr.configuracao import carregar

    clientes: list[httpx.AsyncClient] = []

    def _montar(ambiente: dict[str, str] | None = None, **opcoes: Any):
        config = carregar(ambiente or ambiente_base())
        apps = criar_aplicacoes(config, cliente_painel=httpx.AsyncClient(transport=painel.transporte()), **opcoes)
        interna = httpx.AsyncClient(transport=httpx.ASGITransport(app=apps.interna), base_url="http://fuad-ocr-gateway:8080")
        publica = httpx.AsyncClient(transport=httpx.ASGITransport(app=apps.publica), base_url="https://ocr.staging.example.com")
        clientes.extend([interna, publica])
        return interna, publica

    return _montar


async def eco_da_identidade(pedido, identidade):
    """Tratador de OCR de teste: devolve a identidade que o gateway resolveu."""
    from fastapi.responses import JSONResponse

    return JSONResponse(
        {"consumidor": identidade.consumidor, "escritorio": identidade.escritorio, "origem": identidade.origem}
    )
