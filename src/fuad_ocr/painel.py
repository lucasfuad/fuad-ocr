"""Validação opcional do token da pessoa pela licença assinada (JWT EdDSA) de um servidor de licenças/SSO."""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable
from dataclasses import dataclass

import httpx
import jwt

from fuad_ocr.configuracao import Configuracao
from fuad_ocr.erros import ErroGateway

STATUS_ACEITOS = ("beta", "ativa")
LICENCAS_EM_CACHE_MAXIMO = 10_000


@dataclass(frozen=True)
class Licenca:
    conta_id: str
    features: tuple[str, ...]
    status: str


class ValidadorDoPainel:
    """Pede a licença ao Painel com o `Bearer` da pessoa e confere o JWT EdDSA pelo JWKS.

    O resultado fica em cache pelo SHA-256 do token (nunca o token) por até
    `licenca_cache_s` e nunca além do `exp` da licença.
    """

    def __init__(self, config: Configuracao, cliente: httpx.AsyncClient, relogio: Callable[[], float] = time.time):
        self.config = config
        self.cliente = cliente
        self.relogio = relogio
        self._licencas: dict[str, tuple[float, Licenca]] = {}
        self._jwks: tuple[float, dict[str, jwt.PyJWK]] | None = None

    async def validar(self, token: str) -> Licenca:
        if not self.config.painel_licenca_url:
            raise ErroGateway(401, "token_invalido")
        chave_cache = hashlib.sha256(token.encode()).hexdigest()
        agora = self.relogio()
        guardada = self._licencas.get(chave_cache)
        if guardada and guardada[0] > agora:
            licenca = guardada[1]
        else:
            licenca, expira = await self._buscar_licenca(token)
            self._guardar(chave_cache, min(agora + self.config.licenca_cache_s, expira), licenca, agora)
        if licenca.status not in STATUS_ACEITOS:
            raise ErroGateway(403, "conta_nao_ativa")
        if self.config.feature_painel not in licenca.features:
            raise ErroGateway(403, "licenca_sem_ocr")
        return licenca

    def _guardar(self, chave: str, validade: float, licenca: Licenca, agora: float) -> None:
        """Guarda a licença e mantém o cache limitado: expurga as vencidas e, se ainda
        cheio, descarta as mais antigas."""
        self._licencas.pop(chave, None)
        self._licencas[chave] = (validade, licenca)
        if len(self._licencas) <= LICENCAS_EM_CACHE_MAXIMO:
            return
        for vencida in [c for c, (v, _) in self._licencas.items() if v <= agora]:
            del self._licencas[vencida]
        while len(self._licencas) > LICENCAS_EM_CACHE_MAXIMO:
            del self._licencas[next(iter(self._licencas))]

    async def _buscar_licenca(self, token: str) -> tuple[Licenca, float]:
        try:
            resposta = await self.cliente.get(
                self.config.painel_licenca_url, headers={"Authorization": f"Bearer {token}", "Accept": "application/json"}
            )
        except httpx.HTTPError:
            raise ErroGateway(503, "validacao_indisponivel") from None
        if resposta.status_code in (401, 403):
            raise ErroGateway(401, "token_invalido")
        if resposta.status_code != 200:
            raise ErroGateway(503, "validacao_indisponivel")
        try:
            assinada = resposta.json()["licenseToken"]
            if not isinstance(assinada, str):
                raise TypeError
        except (ValueError, KeyError, TypeError):
            raise ErroGateway(503, "validacao_indisponivel") from None
        claims = await self._conferir(assinada)
        return self._licenca_de(claims), float(claims["exp"])

    async def _conferir(self, assinada: str) -> dict:
        try:
            kid = jwt.get_unverified_header(assinada).get("kid")
        except jwt.PyJWTError:
            raise ErroGateway(401, "token_invalido") from None
        chave = await self._chave(kid)
        try:
            claims = jwt.decode(
                assinada,
                chave.key,
                algorithms=["EdDSA"],
                issuer=self.config.painel_emissor,
                options={"require": ["exp", "iss"], "verify_aud": False},
            )
        except jwt.PyJWTError:
            raise ErroGateway(401, "token_invalido") from None
        if not self._audiencia_aceita(claims):
            raise ErroGateway(401, "token_invalido")
        return claims

    def _audiencia_aceita(self, claims: dict) -> bool:
        aud = claims.get("aud")
        if aud is None:
            instalacao = claims.get("instalacaoId")
            return isinstance(instalacao, str) and instalacao.strip() != ""
        valores = aud if isinstance(aud, list) else [aud]
        return any(str(v) in self.config.painel_audiencias for v in valores)

    def _licenca_de(self, claims: dict) -> Licenca:
        conta = claims.get("contaId")
        features = claims.get("features")
        if not isinstance(conta, str) or not conta.strip() or not isinstance(features, list):
            raise ErroGateway(401, "token_invalido")
        return Licenca(
            conta_id=conta,
            features=tuple(f for f in features if isinstance(f, str)),
            status=claims.get("status") if isinstance(claims.get("status"), str) else "",
        )

    async def _chave(self, kid: str | None) -> jwt.PyJWK:
        agora = self.relogio()
        if self._jwks and self._jwks[0] > agora and kid in self._jwks[1]:
            return self._jwks[1][kid]
        chaves = await self._buscar_jwks()
        self._jwks = (agora + self.config.jwks_cache_s, chaves)
        if kid not in chaves:
            raise ErroGateway(401, "token_invalido")
        return chaves[kid]

    async def _buscar_jwks(self) -> dict[str, jwt.PyJWK]:
        try:
            resposta = await self.cliente.get(self.config.painel_jwks_url)
            resposta.raise_for_status()
            dados = resposta.json()
        except (httpx.HTTPError, json.JSONDecodeError, ValueError):
            raise ErroGateway(503, "validacao_indisponivel") from None
        chaves = {}
        for jwk in dados.get("keys", []):
            try:
                chaves[jwk["kid"]] = jwt.PyJWK.from_dict(jwk, algorithm="EdDSA")
            except (KeyError, jwt.PyJWTError):
                continue
        return chaves
