"""Configuração do gateway lida das variáveis `FUAD_OCR_*`.

Qualquer valor ausente ou inválido impede a subida. A mensagem do erro cita só
o nome da variável (ou o id do consumidor), nunca o valor.
"""

from __future__ import annotations

import ipaddress
import json
import math
from collections.abc import Mapping
from dataclasses import dataclass
from urllib.parse import urlsplit

PREFIXO_TOKEN_CONSUMIDOR = "focr_"
TAMANHO_MINIMO_TOKEN = 32
CONSUMIDORES_DO_APP = ("app-web", "app-desktop")
NOMES_CONHECIDOS: dict[str, str] = {}
AMBIENTES = ("homologacao", "producao")
PRAZO_INTERNO_S = 120.0
LICENCA_CACHE_MAXIMO_S = 300
MAX_PAGINAS_POR_PEDIDO = 10
MAX_BYTES_PEDIDO = 32 * 1024 * 1024
MAX_PIXELS_IMAGEM = 16_000_000
MAX_LADO_IMAGEM = 16_384
VAGAS_GPU = 8
PARTE_POR_CONSUMIDOR = 0.5
RETRY_AFTER_S = 30
PDF_MAX_PAGINAS = 10
PDF_MAX_BYTES = 20 * 1024 * 1024
PDF_ESCALA = 3.0
PDF_ESCALA_MINIMA = 0.5
PDF_ESCALA_MAXIMA = 6.0


class ErroDeConfiguracao(Exception):
    """Configuração inválida; `str()` devolve só o nome da variável ou do consumidor."""


@dataclass(frozen=True)
class Escuta:
    """Endereço de escuta: `host` é um IP ou uma faixa CIDR resolvida na subida."""

    host: str
    porta: int

    @property
    def eh_faixa(self) -> bool:
        return "/" in self.host


@dataclass(frozen=True)
class ConsumidorDeServico:
    id: str
    nome: str
    token: str


@dataclass(frozen=True)
class Configuracao:
    ambiente: str
    escuta_interna: Escuta
    escuta_publica: Escuta
    consumidores: tuple[ConsumidorDeServico, ...]
    host_publico: str
    painel_licenca_url: str
    painel_jwks_url: str
    painel_emissor: str
    painel_audiencias: tuple[str, ...]
    jwks_cache_s: float
    licenca_cache_s: float
    feature_painel: str
    prazo_publico_s: float
    prazo_interno_s: float
    worker_url: str
    worker_segredo: str
    worker_timeout_conexao_s: float
    max_paginas_por_pedido: int = MAX_PAGINAS_POR_PEDIDO
    max_bytes_pedido: int = MAX_BYTES_PEDIDO
    max_pixels_imagem: int = MAX_PIXELS_IMAGEM
    max_lado_imagem: int = MAX_LADO_IMAGEM
    vagas_gpu: int = VAGAS_GPU
    parte_por_consumidor: float = PARTE_POR_CONSUMIDOR
    retry_after_s: int = RETRY_AFTER_S
    pdf_max_paginas: int = PDF_MAX_PAGINAS
    pdf_max_bytes: int = PDF_MAX_BYTES
    pdf_escala: float = PDF_ESCALA


def _obrigatoria(ambiente: Mapping[str, str], nome: str) -> str:
    valor = ambiente.get(nome, "").strip()
    if not valor:
        raise ErroDeConfiguracao(nome)
    return valor


def _numero_positivo(ambiente: Mapping[str, str], nome: str, padrao: float) -> float:
    bruto = ambiente.get(nome)
    if bruto is None or bruto.strip() == "":
        return padrao
    try:
        valor = float(bruto)
    except ValueError:
        raise ErroDeConfiguracao(nome) from None
    if not math.isfinite(valor) or valor <= 0:
        raise ErroDeConfiguracao(nome)
    return valor


def _inteiro_positivo(ambiente: Mapping[str, str], nome: str, padrao: int) -> int:
    bruto = ambiente.get(nome)
    if bruto is None or bruto.strip() == "":
        return padrao
    if not bruto.strip().isdigit() or int(bruto) <= 0:
        raise ErroDeConfiguracao(nome)
    return int(bruto)


def _fracao(ambiente: Mapping[str, str], nome: str, padrao: float) -> float:
    valor = _numero_positivo(ambiente, nome, padrao)
    if valor > 1:
        raise ErroDeConfiguracao(nome)
    return valor


def _escuta(ambiente: Mapping[str, str], nome: str) -> Escuta:
    bruto = _obrigatoria(ambiente, nome)
    host, separador, porta = bruto.rpartition(":")
    if not separador or not porta.isdigit() or not 0 < int(porta) < 65536:
        raise ErroDeConfiguracao(nome)
    host = host.removeprefix("[").removesuffix("]")
    try:
        if "/" in host:
            rede = ipaddress.ip_network(host, strict=True)
            curinga = rede.prefixlen == 0
        else:
            curinga = ipaddress.ip_address(host).is_unspecified
    except ValueError:
        raise ErroDeConfiguracao(nome) from None
    if curinga:
        raise ErroDeConfiguracao(nome)
    return Escuta(host=host, porta=int(porta))


def _consumidores(ambiente: Mapping[str, str]) -> tuple[ConsumidorDeServico, ...]:
    nome = "FUAD_OCR_CONSUMIDORES"
    bruto = ambiente.get(nome, "").strip()
    if not bruto:
        return ()
    try:
        dados = json.loads(bruto)
    except json.JSONDecodeError:
        raise ErroDeConfiguracao(nome) from None
    if not isinstance(dados, dict):
        raise ErroDeConfiguracao(nome)
    consumidores = []
    for id_, valor in dados.items():
        if not isinstance(id_, str) or not id_ or id_ in CONSUMIDORES_DO_APP:
            raise ErroDeConfiguracao(f"{nome}: {id_}")
        if isinstance(valor, str):
            token, nome_exibicao = valor, NOMES_CONHECIDOS.get(id_, id_)
        elif isinstance(valor, dict) and isinstance(valor.get("token"), str):
            token = valor["token"]
            nome_exibicao = valor.get("nome") or NOMES_CONHECIDOS.get(id_, id_)
        else:
            raise ErroDeConfiguracao(f"{nome}: {id_}")
        if not token.startswith(PREFIXO_TOKEN_CONSUMIDOR) or len(token) < TAMANHO_MINIMO_TOKEN:
            raise ErroDeConfiguracao(f"{nome}: {id_}")
        consumidores.append(ConsumidorDeServico(id=id_, nome=str(nome_exibicao), token=token))
    return tuple(consumidores)


def _worker_url(ambiente: Mapping[str, str], nome_ambiente: str) -> str:
    nome = "FUAD_OCR_WORKER_URL"
    url = _obrigatoria(ambiente, nome)
    partes = urlsplit(url)
    if partes.scheme not in ("http", "https") or not partes.hostname:
        raise ErroDeConfiguracao(nome)
    if nome_ambiente == "producao":
        try:
            ipaddress.ip_address(partes.hostname)
        except ValueError:
            raise ErroDeConfiguracao(nome) from None
    return url


def carregar(ambiente: Mapping[str, str]) -> Configuracao:
    """Lê e valida a configuração; levanta `ErroDeConfiguracao` antes de qualquer escuta subir."""
    nome_ambiente = _obrigatoria(ambiente, "FUAD_OCR_AMBIENTE")
    if nome_ambiente not in AMBIENTES:
        raise ErroDeConfiguracao("FUAD_OCR_AMBIENTE")

    interna = _escuta(ambiente, "FUAD_OCR_ESCUTA")
    publica = _escuta(ambiente, "FUAD_OCR_ESCUTA_PUBLICA")
    if interna == publica:
        raise ErroDeConfiguracao("FUAD_OCR_ESCUTA")

    prazo_publico = _numero_positivo(ambiente, "FUAD_OCR_PRAZO_PUBLICO_S", 90.0)
    prazo_interno = _numero_positivo(ambiente, "FUAD_OCR_PRAZO_PEDIDO_S", PRAZO_INTERNO_S)
    timeout_conexao = _numero_positivo(ambiente, "FUAD_OCR_WORKER_TIMEOUT_CONEXAO_S", 3.0)
    if timeout_conexao >= min(prazo_publico, prazo_interno):
        raise ErroDeConfiguracao("FUAD_OCR_WORKER_TIMEOUT_CONEXAO_S")

    licenca_cache = _numero_positivo(ambiente, "FUAD_OCR_LICENCA_CACHE_S", float(LICENCA_CACHE_MAXIMO_S))
    if licenca_cache > LICENCA_CACHE_MAXIMO_S:
        raise ErroDeConfiguracao("FUAD_OCR_LICENCA_CACHE_S")

    max_bytes_pedido = _inteiro_positivo(ambiente, "FUAD_OCR_MAX_BYTES_PEDIDO", MAX_BYTES_PEDIDO)
    # O limite da parte `pdf` não passa do teto do corpo, que é lido antes de separar as partes.
    pdf_max_bytes = _inteiro_positivo(ambiente, "FUAD_OCR_PDF_MAX_BYTES", min(PDF_MAX_BYTES, max_bytes_pedido))
    if pdf_max_bytes > max_bytes_pedido:
        raise ErroDeConfiguracao("FUAD_OCR_PDF_MAX_BYTES")
    pdf_escala = _numero_positivo(ambiente, "FUAD_OCR_PDF_ESCALA", PDF_ESCALA)
    if not PDF_ESCALA_MINIMA <= pdf_escala <= PDF_ESCALA_MAXIMA:
        raise ErroDeConfiguracao("FUAD_OCR_PDF_ESCALA")

    # Validação opcional do token da pessoa por um servidor de licenças (JWT EdDSA + JWKS). Sem
    # `FUAD_OCR_PAINEL_LICENCA_URL`, só tokens de consumidor de serviço entram; o resto recebe 401.
    painel_licenca_url = ambiente.get("FUAD_OCR_PAINEL_LICENCA_URL", "").strip()
    painel_jwks_url = ambiente.get("FUAD_OCR_PAINEL_JWKS_URL", "").strip()
    painel_emissor = ambiente.get("FUAD_OCR_PAINEL_EMISSOR", "").strip()
    if painel_licenca_url:
        for nome, valor in (("FUAD_OCR_PAINEL_JWKS_URL", painel_jwks_url), ("FUAD_OCR_PAINEL_EMISSOR", painel_emissor)):
            if not valor:
                raise ErroDeConfiguracao(nome)
    audiencias = tuple(
        a.strip() for a in ambiente.get("FUAD_OCR_PAINEL_AUDIENCIAS", "app-web,app-desktop").split(",") if a.strip()
    )

    return Configuracao(
        ambiente=nome_ambiente,
        escuta_interna=interna,
        escuta_publica=publica,
        consumidores=_consumidores(ambiente),
        host_publico=ambiente.get("FUAD_OCR_HOST_PUBLICO", "").strip(),
        painel_licenca_url=painel_licenca_url,
        painel_jwks_url=painel_jwks_url,
        painel_emissor=painel_emissor,
        painel_audiencias=audiencias,
        jwks_cache_s=_numero_positivo(ambiente, "FUAD_OCR_JWKS_CACHE_S", 3600.0),
        licenca_cache_s=licenca_cache,
        feature_painel=ambiente.get("FUAD_OCR_FEATURE_PAINEL", "").strip() or "ocr",
        prazo_publico_s=prazo_publico,
        prazo_interno_s=prazo_interno,
        worker_url=_worker_url(ambiente, nome_ambiente),
        worker_segredo=_obrigatoria(ambiente, "FUAD_OCR_WORKER_SEGREDO"),
        worker_timeout_conexao_s=timeout_conexao,
        max_paginas_por_pedido=_inteiro_positivo(ambiente, "FUAD_OCR_MAX_PAGINAS_POR_PEDIDO", MAX_PAGINAS_POR_PEDIDO),
        max_bytes_pedido=max_bytes_pedido,
        max_pixels_imagem=_inteiro_positivo(ambiente, "FUAD_OCR_MAX_PIXELS_IMAGEM", MAX_PIXELS_IMAGEM),
        max_lado_imagem=_inteiro_positivo(ambiente, "FUAD_OCR_MAX_LADO_IMAGEM", MAX_LADO_IMAGEM),
        vagas_gpu=_inteiro_positivo(ambiente, "FUAD_OCR_VAGAS_GPU", VAGAS_GPU),
        parte_por_consumidor=_fracao(ambiente, "FUAD_OCR_PARTE_POR_CONSUMIDOR", PARTE_POR_CONSUMIDOR),
        retry_after_s=_inteiro_positivo(ambiente, "FUAD_OCR_RETRY_AFTER_S", RETRY_AFTER_S),
        pdf_max_paginas=_inteiro_positivo(ambiente, "FUAD_OCR_PDF_MAX_PAGINAS", PDF_MAX_PAGINAS),
        pdf_max_bytes=pdf_max_bytes,
        pdf_escala=pdf_escala,
    )
