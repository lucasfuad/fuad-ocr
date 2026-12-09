"""Configuração do worker lida das variáveis `FUAD_OCR_*`.

Como no gateway, valor ausente usa o padrão e valor inválido impede a subida; a
mensagem do erro cita só o nome da variável, nunca o valor.
"""

from __future__ import annotations

import ipaddress
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from urllib.parse import urlsplit

from fuad_ocr.alinhamento import _DESLIGADO, _LIGADO, ConfigDetector, configuracao_do_detector
from fuad_ocr.configuracao import (
    MAX_BYTES_PEDIDO,
    MAX_LADO_IMAGEM,
    MAX_PIXELS_IMAGEM,
    ErroDeConfiguracao,
    Escuta,
    _escuta,
    _fracao,
    _inteiro_positivo,
    _numero_positivo,
    _obrigatoria,
)
from fuad_ocr.worker.reciclagem import ConfigReciclagem, carregar_reciclagem

MODELO_PADRAO = "LightOnOCR-2-1B"
ESCUTA_PADRAO = "127.0.0.1:8100"
# Fora da rota espelhada da WSL, que leva o TCP de 127.0.0.1 ao Windows.
VLLM_PADRAO = "http://127.0.0.2:8000"
MAX_TOKENS = 4096
PRAZO_S = 120.0
VAGAS = 8
GPU_MEMORIA = 0.85
TAMANHO_MINIMO_SEGREDO = 32
DETECTOR_MODELO = "PP-OCRv6_small_det"
PESOS_DIR = "/pesos"
MANIFESTO = "SHA256SUMS"
_HEX64 = re.compile(r"[0-9a-f]{64}")


@dataclass(frozen=True)
class ConfigPesos:
    diretorio: Path
    ancora: str
    manifesto: str


@dataclass(frozen=True)
class ConfigWorker:
    segredo: str
    gateway: str
    escuta: Escuta
    vllm_url: str
    modelo: str
    max_tokens: int
    prazo_s: float
    vagas: int
    max_bytes: int
    max_pixels: int
    max_lado: int
    pesos_dir: Path
    pesos_sha256: str
    pesos_manifesto: str
    gpu_memoria: float
    detector: ConfigDetector
    detector_modelo: str
    detector_dir: Path
    branco_ligado: bool = True  # página em branco não vai ao modelo
    reciclagem: ConfigReciclagem = ConfigReciclagem()


def ler_pesos(ambiente: Mapping[str, str]) -> ConfigPesos:
    """Diretório, âncora (`FUAD_OCR_PESOS_SHA256`) e nome do manifesto do volume de pesos."""
    ancora = _obrigatoria(ambiente, "FUAD_OCR_PESOS_SHA256").lower()
    if not _HEX64.fullmatch(ancora):
        raise ErroDeConfiguracao("FUAD_OCR_PESOS_SHA256")
    manifesto = (ambiente.get("FUAD_OCR_PESOS_MANIFESTO") or MANIFESTO).strip()
    if not manifesto or "/" in manifesto or manifesto in (".", ".."):
        raise ErroDeConfiguracao("FUAD_OCR_PESOS_MANIFESTO")
    return ConfigPesos(Path((ambiente.get("FUAD_OCR_PESOS_DIR") or PESOS_DIR).strip()), ancora, manifesto)


def ler_fracao_da_gpu(ambiente: Mapping[str, str]) -> float:
    return _fracao(ambiente, "FUAD_OCR_VLLM_GPU_MEMORIA", GPU_MEMORIA)


def _gateway(ambiente: Mapping[str, str]) -> str:
    nome = "FUAD_OCR_GATEWAY_ENDERECO"
    try:
        endereco = ipaddress.ip_address(_obrigatoria(ambiente, nome))
    except ValueError:
        raise ErroDeConfiguracao(nome) from None
    if endereco.is_unspecified or endereco.is_multicast:
        raise ErroDeConfiguracao(nome)
    return str(endereco)


def _vllm_url(ambiente: Mapping[str, str]) -> str:
    """O vLLM escuta só em localhost: qualquer outro endereço impede a subida."""
    nome = "FUAD_OCR_VLLM_URL"
    url = (ambiente.get(nome) or VLLM_PADRAO).strip().rstrip("/")
    partes = urlsplit(url)
    if partes.scheme != "http" or not partes.hostname or partes.path not in ("", "/"):
        raise ErroDeConfiguracao(nome)
    if partes.hostname != "localhost":
        try:
            if not ipaddress.ip_address(partes.hostname).is_loopback:
                raise ErroDeConfiguracao(nome)
        except ValueError:
            raise ErroDeConfiguracao(nome) from None
    return url


def carregar_worker(ambiente: Mapping[str, str]) -> ConfigWorker:
    """Lê e valida a configuração do adaptador antes de qualquer escuta subir."""
    segredo = _obrigatoria(ambiente, "FUAD_OCR_WORKER_SEGREDO")
    if len(segredo) < TAMANHO_MINIMO_SEGREDO:
        raise ErroDeConfiguracao("FUAD_OCR_WORKER_SEGREDO")
    gateway = _gateway(ambiente)
    escuta = _escuta({"FUAD_OCR_WORKER_ESCUTA": ambiente.get("FUAD_OCR_WORKER_ESCUTA") or ESCUTA_PADRAO}, "FUAD_OCR_WORKER_ESCUTA")
    if escuta.eh_faixa:
        raise ErroDeConfiguracao("FUAD_OCR_WORKER_ESCUTA")
    pesos = ler_pesos(ambiente)
    modelo = (ambiente.get("FUAD_OCR_MODELO") or MODELO_PADRAO).strip()
    detector_modelo = (ambiente.get("FUAD_OCR_DETECTOR_MODELO") or DETECTOR_MODELO).strip()
    return ConfigWorker(
        segredo=segredo,
        gateway=gateway,
        escuta=escuta,
        vllm_url=_vllm_url(ambiente),
        modelo=modelo,
        max_tokens=_inteiro_positivo(ambiente, "FUAD_OCR_VLLM_MAX_TOKENS", MAX_TOKENS),
        prazo_s=_numero_positivo(ambiente, "FUAD_OCR_WORKER_PRAZO_S", PRAZO_S),
        vagas=_inteiro_positivo(ambiente, "FUAD_OCR_WORKER_VAGAS", VAGAS),
        max_bytes=_inteiro_positivo(ambiente, "FUAD_OCR_WORKER_MAX_BYTES", MAX_BYTES_PEDIDO),
        max_pixels=_inteiro_positivo(ambiente, "FUAD_OCR_MAX_PIXELS_IMAGEM", MAX_PIXELS_IMAGEM),
        max_lado=_inteiro_positivo(ambiente, "FUAD_OCR_MAX_LADO_IMAGEM", MAX_LADO_IMAGEM),
        pesos_dir=pesos.diretorio,
        pesos_sha256=pesos.ancora,
        pesos_manifesto=pesos.manifesto,
        gpu_memoria=ler_fracao_da_gpu(ambiente),
        detector=configuracao_do_detector(ambiente),
        detector_modelo=detector_modelo,
        detector_dir=Path((ambiente.get("FUAD_OCR_DETECTOR_DIR") or str(pesos.diretorio / "detector")).strip()),
        branco_ligado=_ligado(ambiente, "FUAD_OCR_BRANCO_LIGADO"),
        reciclagem=carregar_reciclagem(ambiente),
    )


def _ligado(ambiente: Mapping[str, str], nome: str) -> bool:
    bruto = (ambiente.get(nome) or "1").strip().lower()
    if bruto not in _LIGADO | _DESLIGADO:
        raise ErroDeConfiguracao(nome)
    return bruto in _LIGADO
