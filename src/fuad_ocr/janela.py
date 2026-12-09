"""Leitura da janela de imagens ou do PDF: corpo com corte no limite e multipart só em memória.

O `request.form()` do Starlette guarda cada arquivo em `SpooledTemporaryFile`,
o que a regra do projeto proíbe (nenhuma parte em arquivo temporário). Aqui o
corpo vem por `request.stream()`, para no primeiro byte acima do limite e é
separado por busca de bytes; as páginas existem só como `bytes` em memória.
"""

from __future__ import annotations

import json
import re
import uuid
from dataclasses import dataclass

from fastapi import Request

from fuad_ocr.autenticacao import Identidade
from fuad_ocr.erros import ErroGateway
from fuad_ocr.imagens import TIPOS_ACEITOS

TIPO_DO_PDF = "application/pdf"
_UUID = re.compile(r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}")
_NOME = re.compile(r'(?:^|;)\s*name\s*=\s*(?:"([^"]*)"|([^;\s]+))', re.IGNORECASE)
_FRONTEIRA = re.compile(r'(?:^|;)\s*boundary\s*=\s*(?:"([^"]+)"|([^;\s]+))', re.IGNORECASE)


@dataclass(frozen=True)
class Parte:
    nome: str
    tipo: str | None
    dados: bytes


@dataclass(frozen=True)
class PaginaRecebida:
    numero: int
    tipo: str
    dados: bytes


@dataclass(frozen=True)
class Janela:
    paginas: tuple[PaginaRecebida, ...]
    escritorio: str


@dataclass(frozen=True)
class PedidoPdf:
    """PDF pequeno: os bytes da parte `pdf`, só em memória, e o escritório."""

    dados: bytes
    escritorio: str


def invalido(campo: str) -> ErroGateway:
    return ErroGateway(400, "pedido_invalido", extras={"campo": campo})


def fronteira_do(tipo_do_corpo: str) -> bytes:
    """Fronteira do `multipart/form-data`; outro tipo de corpo é `415`, sem fronteira é `400`."""
    tipo, _, parametros = tipo_do_corpo.partition(";")
    if tipo.strip().lower() != "multipart/form-data":
        raise ErroGateway(415, "tipo_nao_suportado")
    achado = _FRONTEIRA.search(parametros)
    fronteira = (achado.group(1) or achado.group(2)) if achado else ""
    if not fronteira or len(fronteira) > 200:
        raise invalido("corpo")
    return fronteira.encode("latin-1", errors="replace")


def recusar_pelo_tamanho_declarado(pedido: Request, limite: int) -> None:
    declarado = pedido.headers.get("content-length", "").strip()
    if declarado.isdigit() and int(declarado) > limite:
        raise ErroGateway(413, "limite_tamanho", extras={"limite": limite})


async def ler_corpo(pedido: Request, limite: int) -> bytes:
    """Lê o corpo em pedaços e para no primeiro byte acima do limite (`413 limite_tamanho`)."""
    recusar_pelo_tamanho_declarado(pedido, limite)
    corpo = bytearray()
    async for pedaco in pedido.stream():
        corpo += pedaco
        if len(corpo) > limite:
            raise ErroGateway(413, "limite_tamanho", extras={"limite": limite})
    return bytes(corpo)


def _cabecalhos(bruto: bytes) -> tuple[str, str | None]:
    nome, tipo = None, None
    for linha in bruto.decode("utf-8", errors="replace").split("\r\n"):
        chave, separador, valor = linha.partition(":")
        if not separador:
            continue
        chave = chave.strip().lower()
        if chave == "content-disposition":
            disposicao, _, parametros = valor.strip().partition(";")
            achado = _NOME.search(parametros)
            if disposicao.strip().lower() == "form-data" and achado:
                nome = achado.group(1) if achado.group(1) is not None else achado.group(2)
        elif chave == "content-type":
            tipo = valor.split(";", 1)[0].strip().lower() or None
    if not nome:
        raise invalido("corpo")
    return nome, tipo


def _fim_de_delimitador(corpo: bytes, posicao: int) -> bool:
    """Depois de `--fronteira` vem `--` (fim) ou espaços opcionais e CRLF (RFC 2046)."""
    if corpo[posicao : posicao + 2] == b"--":
        return True
    while corpo[posicao : posicao + 1] in (b" ", b"\t"):
        posicao += 1
    return corpo[posicao : posicao + 2] == b"\r\n"


def separar_partes(corpo: bytes, fronteira: bytes, *, max_partes: int) -> list[Parte]:
    """Separa o multipart por busca de bytes; malformado é `400 corpo`, partes demais é `413`."""
    delimitador = b"--" + fronteira
    posicao = corpo.find(delimitador)
    if posicao < 0:
        raise invalido("corpo")
    partes: list[Parte] = []
    while True:
        posicao += len(delimitador)
        if corpo[posicao : posicao + 2] == b"--":
            return partes
        while corpo[posicao : posicao + 1] in (b" ", b"\t"):
            posicao += 1
        if corpo[posicao : posicao + 2] != b"\r\n":
            raise invalido("corpo")
        posicao += 2
        if corpo[posicao : posicao + 2] == b"\r\n":
            bruto, inicio = b"", posicao + 2
        else:
            fim_dos_cabecalhos = corpo.find(b"\r\n\r\n", posicao)
            if fim_dos_cabecalhos < 0:
                raise invalido("corpo")
            bruto, inicio = corpo[posicao:fim_dos_cabecalhos], fim_dos_cabecalhos + 4
        busca = inicio
        while True:
            # Bytes de imagem podem conter `\r\n--fronteira` seguido de outra coisa; só
            # vale como fim da parte o delimitador completo.
            fim = corpo.find(b"\r\n" + delimitador, busca)
            if fim < 0:
                raise invalido("corpo")
            if _fim_de_delimitador(corpo, fim + 2 + len(delimitador)):
                break
            busca = fim + 1
        if len(partes) >= max_partes:
            raise ErroGateway(413, "limite_paginas", extras={"limite": max_partes - 1})
        nome, tipo = _cabecalhos(bruto)
        partes.append(Parte(nome=nome, tipo=tipo, dados=corpo[inicio:fim]))
        posicao = fim + 2


def _metadados(partes: list[Parte]) -> dict:
    metadados = [p for p in partes if p.nome == "metadados"]
    if len(metadados) != 1:
        raise invalido("metadados")
    try:
        dados = json.loads(metadados[0].dados.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        raise invalido("metadados") from None
    if not isinstance(dados, dict):
        raise invalido("metadados")
    return dados


def _escritorio(dados: dict, identidade: Identidade) -> str:
    """Escritório dos metadados (consumidor de serviço, UUID da conta no servidor de licenças) ou da licença (token da pessoa)."""
    if identidade.origem == "servico":
        escritorio = dados.get("escritorio")
        if not isinstance(escritorio, str) or not _UUID.fullmatch(escritorio):
            raise invalido("escritorio")
        return str(uuid.UUID(escritorio))
    return identidade.escritorio or ""


def eh_pedido_de_pdf(partes: list[Parte]) -> bool:
    return any(p.nome == "pdf" for p in partes)


def ler_pdf(partes: list[Parte], identidade: Identidade, *, max_bytes: int) -> PedidoPdf:
    """Uma parte `pdf` (`application/pdf`) e os metadados; nada de páginas no mesmo pedido.

    O limite de bytes vale para a parte, antes de qualquer abertura do PDF.
    """
    pdfs = [p for p in partes if p.nome == "pdf"]
    outras = [p for p in partes if p.nome not in ("pdf", "metadados")]
    if len(pdfs) != 1 or outras or pdfs[0].tipo != TIPO_DO_PDF:
        raise invalido("pdf")
    if len(pdfs[0].dados) > max_bytes:
        raise ErroGateway(413, "limite_tamanho", extras={"limite": max_bytes})
    dados = _metadados(partes)
    if "paginas" in dados:
        raise invalido("paginas")
    return PedidoPdf(dados=pdfs[0].dados, escritorio=_escritorio(dados, identidade))


def ler_janela(partes: list[Parte], identidade: Identidade, *, max_paginas: int) -> Janela:
    """Valida os metadados e casa cada número com a parte `pagina-<n>`, na ordem dos metadados."""
    dados = _metadados(partes)

    numeros = dados.get("paginas")
    if not isinstance(numeros, list):
        raise invalido("paginas")
    por_nome: dict[str, Parte] = {}
    for parte in partes:
        if parte.nome == "metadados":
            continue
        if not parte.nome.startswith("pagina-") or parte.nome in por_nome:
            raise invalido("paginas")
        por_nome[parte.nome] = parte
    if len(numeros) > max_paginas or len(por_nome) > max_paginas:
        raise ErroGateway(413, "limite_paginas", extras={"limite": max_paginas})
    if not numeros or any(type(n) is not int or n < 1 for n in numeros) or len(set(numeros)) != len(numeros):
        raise invalido("paginas")
    if {f"pagina-{n}" for n in numeros} != set(por_nome):
        raise invalido("paginas")
    paginas = []
    for numero in numeros:
        parte = por_nome[f"pagina-{numero}"]
        if parte.tipo not in TIPOS_ACEITOS:
            raise invalido("paginas")
        paginas.append(PaginaRecebida(numero=numero, tipo=parte.tipo, dados=parte.dados))

    return Janela(paginas=tuple(paginas), escritorio=_escritorio(dados, identidade))
