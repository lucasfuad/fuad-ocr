"""Apoio dos testes de PDF: PDFs sintéticos montados à mão e worker que lê a largura da página.

Os PDFs são gerados aqui, byte a byte, com páginas de texto curto e retângulos;
nenhum é documento real. O tamanho exato vem de um objeto de enchimento que
nenhuma página referencia. O PDF cifrado usa o tratador de segurança padrão
(RC4 de 40 bits, revisão 2), com a senha de usuário não vazia.
"""

from __future__ import annotations

import hashlib
import random
import struct
from dataclasses import dataclass
from typing import Any

from apoio_ocr import TEXTO_UTIL, WorkerFalso

A4 = (595.0, 842.0)
A3 = (842.0, 1191.0)
A2 = (1191.0, 1684.0)
MB = 1024 * 1024
_PREENCHIMENTO = bytes.fromhex(
    "28bf4e5e4e758a4164004e56fffa01082e2e00b6d0683e802f0ca9fe6453697a"
)


def _rc4(chave: bytes, dados: bytes) -> bytes:
    s = list(range(256))
    j = 0
    for i in range(256):
        j = (j + s[i] + chave[i % len(chave)]) % 256
        s[i], s[j] = s[j], s[i]
    i = j = 0
    saida = bytearray()
    for byte in dados:
        i = (i + 1) % 256
        j = (j + s[i]) % 256
        s[i], s[j] = s[j], s[i]
        saida.append(byte ^ s[(s[i] + s[j]) % 256])
    return bytes(saida)


def _completar(senha: str) -> bytes:
    return (senha.encode("latin-1") + _PREENCHIMENTO)[:32]


@dataclass(frozen=True)
class _Cifra:
    chave: bytes
    o: bytes
    u: bytes
    p: int
    id_: bytes

    @classmethod
    def para(cls, senha: str, dono: str = "dono-sintetico") -> "_Cifra":
        p = -44
        id_ = hashlib.md5(b"fuad-ocr-pdf-sintetico").digest()
        o = _rc4(hashlib.md5(_completar(dono)).digest()[:5], _completar(senha))
        chave = hashlib.md5(_completar(senha) + o + struct.pack("<i", p) + id_).digest()[:5]
        return cls(chave=chave, o=o, u=_rc4(chave, _PREENCHIMENTO), p=p, id_=id_)

    def do_objeto(self, numero: int, dados: bytes) -> bytes:
        chave = hashlib.md5(self.chave + numero.to_bytes(3, "little") + b"\x00\x00").digest()[:10]
        return _rc4(chave, dados)


def _conteudo(numero: int, largura: float, altura: float, texto: str) -> bytes:
    linha = f"Pagina {numero} {texto}".replace("\\", "").replace("(", "").replace(")", "")
    return (
        f"0.2 0.2 0.2 rg 36 36 {largura - 72:.0f} 4 re f "
        f"BT /F1 18 Tf 48 {altura - 72:.0f} Td ({linha}) Tj ET"
    ).encode("latin-1")


def _montar(
    medidas: list[tuple[float, float]], texto: str, cifra: _Cifra | None, enchimento: int, comentario: int
) -> bytes:
    objetos: list[bytes] = []
    n = len(medidas)
    filhos = " ".join(f"{4 + 2 * i} 0 R" for i in range(n))
    objetos.append(b"<< /Type /Catalog /Pages 2 0 R >>")
    objetos.append(f"<< /Type /Pages /Kids [{filhos}] /Count {n} >>".encode())
    objetos.append(b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>")
    for i, (largura, altura) in enumerate(medidas):
        numero_conteudo = 5 + 2 * i
        objetos.append(
            f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {largura:g} {altura:g}] "
            f"/Resources << /Font << /F1 3 0 R >> >> /Contents {numero_conteudo} 0 R >>".encode()
        )
        fluxo = _conteudo(i + 1, largura, altura, texto)
        if cifra:
            fluxo = cifra.do_objeto(numero_conteudo, fluxo)
        objetos.append(b"<< /Length %d >>\nstream\n" % len(fluxo) + fluxo + b"\nendstream")
    if enchimento:
        sorteio = random.Random(enchimento)
        dados = sorteio.randbytes(enchimento)
        objetos.append(b"<< /Length %d >>\nstream\n" % len(dados) + dados + b"\nendstream")
    numero_cifra = None
    if cifra:
        objetos.append(
            b"<< /Filter /Standard /V 1 /R 2 /O <" + cifra.o.hex().encode() + b"> /U <"
            + cifra.u.hex().encode() + b"> /P %d >>" % cifra.p
        )
        numero_cifra = len(objetos)

    corpo = bytearray(b"%PDF-1.4\n%\xe2\xe3\xcf\xd3\n")
    corpo += b"%" + b" " * comentario + b"\n"
    posicoes = []
    for indice, objeto in enumerate(objetos, start=1):
        posicoes.append(len(corpo))
        corpo += b"%d 0 obj\n" % indice + objeto + b"\nendobj\n"
    inicio_xref = len(corpo)
    corpo += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objetos) + 1)
    for posicao in posicoes:
        corpo += b"%010d 00000 n \n" % posicao
    trailer = b"<< /Size %d /Root 1 0 R" % (len(objetos) + 1)
    if cifra:
        ident = cifra.id_.hex().encode()
        trailer += b" /Encrypt %d 0 R /ID [<%s> <%s>]" % (numero_cifra, ident, ident)
    corpo += b"trailer\n" + trailer + b" >>\nstartxref\n%d\n%%%%EOF\n" % inicio_xref
    return bytes(corpo)


def pdf_sintetico(
    paginas: int | list[tuple[float, float]] = 3,
    *,
    tamanho: int | None = None,
    texto: str = "documento sintetico",
    senha: str | None = None,
) -> bytes:
    """PDF de `paginas` páginas (A4 por padrão ou as medidas em pontos), com `tamanho` exato em bytes."""
    medidas = [A4] * paginas if isinstance(paginas, int) else list(paginas)
    cifra = _Cifra.para(senha) if senha is not None else None
    if tamanho is None:
        return _montar(medidas, texto, cifra, 0, 0)
    enchimento = max(0, tamanho - len(_montar(medidas, texto, cifra, 0, 0)) - 64)
    for _ in range(8):
        atual = len(_montar(medidas, texto, cifra, enchimento, 0))
        if atual == tamanho:
            return _montar(medidas, texto, cifra, enchimento, 0)
        if 0 < tamanho - atual <= 8:
            break
        enchimento += tamanho - atual
    resultado = _montar(medidas, texto, cifra, enchimento, 0)
    resultado = _montar(medidas, texto, cifra, enchimento, tamanho - len(resultado))
    if len(resultado) != tamanho:
        raise AssertionError("não consegui montar o PDF com o tamanho pedido")
    return resultado


def pedido_pdf(
    dados: bytes,
    *,
    escritorio: str | None = "0190f0c2-0000-7000-8000-00000000e5c0",
    metadados: dict[str, Any] | None = None,
    tipo: str = "application/pdf",
    extras: list[tuple[str, tuple[str | None, bytes | str, str]]] | None = None,
) -> dict[str, Any]:
    """Argumentos de `httpx.post` para um PDF em multipart: parte `pdf` e parte `metadados`."""
    import json

    if metadados is None:
        metadados = {} if escritorio is None else {"escritorio": escritorio}
    arquivos = [("metadados", (None, json.dumps(metadados), "application/json")), ("pdf", ("documento.pdf", dados, tipo))]
    return {"files": arquivos + (extras or [])}


def dimensoes_png(imagem: bytes) -> tuple[int, int]:
    assert imagem.startswith(b"\x89PNG\r\n\x1a\n") and imagem[12:16] == b"IHDR"
    return struct.unpack(">II", imagem[16:24])


class WorkerDoPdf(WorkerFalso):
    """Worker de teste que responde pela largura do PNG recebido (a página rasterizada não leva rótulo)."""

    def comportamento(self, imagem: bytes) -> dict[str, Any]:
        largura, altura = dimensoes_png(imagem)
        padrao = {"texto": f"{TEXTO_UTIL} largura {largura} altura {altura}"}
        return {**padrao, **self.comportamentos.get(str(largura), {})}
