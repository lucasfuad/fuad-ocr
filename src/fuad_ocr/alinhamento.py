"""Linhas com caixa e confiança, lado do worker: lógica pura, sem GPU.

O worker entrega a este módulo o markdown da página, os tokens do
vLLM (bytes UTF-8 e logprob) e os polígonos do detector de linhas (PP-OCRv6 det
na CPU, em pixels), e recebe as linhas `{ini, fim, caixa, confianca}` com
`ini` e `fim` em code points sobre o markdown. O gateway converte os offsets
para UTF-16 (`fuad_ocr.linhas`). Nada daqui registra texto, token ou caixa:
falha do detector registra só o tipo do erro.
"""

from __future__ import annotations

import asyncio
import logging
import math
import re
import statistics
from collections.abc import Awaitable, Callable, Mapping, Sequence
from dataclasses import dataclass
from itertools import pairwise
from typing import Any

from fuad_ocr.configuracao import ErroDeConfiguracao

registro = logging.getLogger("fuad_ocr.alinhamento")

Caixa = tuple[float, float, float, float]  # x, y, largura, altura em frações da imagem; origem no topo

DISPOSITIVO_DO_DETECTOR = "cpu"
TETO_PADRAO_MS = 5000
TETO_MAXIMO_MS = 600_000
CASAS = 6

# Alinhamento. Densidade = largura ÷ (caracteres × altura mediana × proporção),
# estimada por página; um ensaio no worker real pode recalibrar estas constantes.
DENSIDADE_NOMINAL = 0.5
TOLERANCIA_INICIAL = math.log(2.5)
TOLERANCIA = math.log(1.35)
# Pular uma caixa sai barato (o detector acha carimbo, número de página e célula de tabela que o
# texto não explica); pular uma linha custa o resto da tolerância, para que casar valha a pena só
# dentro dela. Cada caixa a mais num parágrafo paga um pouco, para preferir a caixa única.
FRACAO_DO_PULO_DE_CAIXA = 0.15
CUSTO_DA_CAIXA_EXTRA = 0.02
# Casamento que não segue a geometria do anterior (outra coluna, salto vertical que não casa
# com as linhas puladas) paga um recomeço; a vizinhança conferida vai até 4 linhas e 6 caixas puladas.
CUSTO_DE_RECOMECO = 0.3
MAX_LINHAS_PULADAS = 4
MAX_CAIXAS_PULADAS = 6
FOLGA_DO_PARAGRAFO = 0.8  # espaço extra aceito entre duas linhas seguidas, em passos de linha
MARGEM_DE_AMBIGUIDADE = 0.05
MAX_CAIXAS_POR_LINHA = 8
SOBREPOSICAO_DA_FAIXA = 0.6
VAO_DA_LINHA_PARTIDA = 1.0  # em alturas de linha
RECUO_MAXIMO = 3.0  # diferença de margem esquerda aceita entre linhas seguidas, em alturas de linha
COBERTURA_MINIMA = 0.6  # com menos caixas que 60% das linhas, a página sai sem caixas
LARGURA_DO_PARAGRAFO = 0.8  # num parágrafo quebrado, toda linha antes da última tem 80% da maior

# --- recorte do markdown

_TITULO = re.compile(r"#{1,6}(?:[ \t]+|$)")
_CITACAO = re.compile(r">[ \t]*")
_MARCADOR = re.compile(r"[-*+][ \t]+")
_SEPARADOR_DE_TABELA = re.compile(r"\|?\s*:?-{3,}:?\s*(?:\|\s*:?-{3,}:?\s*)*\|?")
_REGUA = re.compile(r"(?:-[ \t]*){3,}|(?:\*[ \t]*){3,}|(?:_[ \t]*){3,}")
_CERCA = re.compile(r"(?:`{3,}|~{3,}).*")
_TABELA_HTML = re.compile(r"</?(?:table|thead|tbody|tr|td|th)\b", re.IGNORECASE)
_MARCACAO_EM_LINHA = frozenset("*_`~")


@dataclass(frozen=True)
class LinhaDoTexto:
    """Uma linha do markdown: `ini` e `fim` em code points, sem a marcação de bloco."""

    ini: int
    fim: int
    tabela: bool = False


def _linhas_de_tabela(fisicas: list[str]) -> set[int]:
    """Índices das linhas físicas que pertencem a uma tabela markdown com barras, com ou sem
    `|` nas pontas: o cabeçalho antes do separador e as linhas seguidas depois dele."""
    na_tabela: set[int] = set()
    for i, fisica in enumerate(fisicas):
        separador = fisica.strip()
        if "|" not in separador or not _SEPARADOR_DE_TABELA.fullmatch(separador):
            continue
        if i == 0 or "|" not in fisicas[i - 1]:
            continue
        na_tabela.update((i - 1, i))
        for j in range(i + 1, len(fisicas)):
            if not fisicas[j].strip() or "|" not in fisicas[j]:
                break
            na_tabela.add(j)
    return na_tabela


def segmentar(texto: str) -> list[LinhaDoTexto]:
    """Uma linha por linha não vazia do markdown, com a marcação de bloco fora do intervalo."""
    linhas: list[LinhaDoTexto] = []
    fisicas = texto.split("\n")
    na_tabela = _linhas_de_tabela(fisicas)
    inicio = 0
    for indice, fisica in enumerate(fisicas):
        fim = inicio + len(fisica)
        linha = _recortar(texto, inicio, fim, em_tabela=indice in na_tabela)
        if linha is not None:
            linhas.append(linha)
        inicio = fim + 1
    return linhas


def _sem_espacos(texto: str, ini: int, fim: int) -> tuple[int, int]:
    while ini < fim and texto[ini].isspace():
        ini += 1
    while fim > ini and texto[fim - 1].isspace():
        fim -= 1
    return ini, fim


def _recortar(texto: str, ini: int, fim: int, *, em_tabela: bool = False) -> LinhaDoTexto | None:
    ini, fim = _sem_espacos(texto, ini, fim)
    if ini == fim:
        return None
    conteudo = texto[ini:fim]
    if _SEPARADOR_DE_TABELA.fullmatch(conteudo) or _REGUA.fullmatch(conteudo) or _CERCA.fullmatch(conteudo):
        return None
    while True:
        marcacao = _TITULO.match(texto, ini, fim) or _CITACAO.match(texto, ini, fim) or _MARCADOR.match(texto, ini, fim)
        if marcacao is None or marcacao.end() == ini:
            break
        ini, fim = _sem_espacos(texto, marcacao.end(), fim)
        if ini == fim:
            return None
    if texto[ini] == "|" or em_tabela:
        # Tabela markdown: a linha inteira, sem as barras das pontas.
        while ini < fim and (texto[ini] == "|" or texto[ini].isspace()):
            ini += 1
        while fim > ini and (texto[fim - 1] == "|" or texto[fim - 1].isspace()) and texto[fim - 2 : fim] != "\\|":
            fim -= 1
        return LinhaDoTexto(ini, fim, tabela=True) if ini < fim else None
    if texto[ini] == "<" and _TABELA_HTML.search(texto, ini, fim):
        return LinhaDoTexto(ini, fim, tabela=True)
    return LinhaDoTexto(ini, fim)


def comprimento_visivel(conteudo: str) -> int:
    """Caracteres que aparecem na imagem: a ênfase em linha (`**`, `_`, crase) não ocupa largura."""
    return sum(1 for c in conteudo if c not in _MARCACAO_EM_LINHA)


# --- confiança pelos logprobs


@dataclass(frozen=True)
class Token:
    """Um token gerado pelo vLLM: os `bytes` UTF-8 e o `logprob` (ou `None`, quando faltou)."""

    bytes: bytes
    logprob: float | None


def confianca(logprobs: Sequence[float | None]) -> float | None:
    """Média de `exp(logprob)`, em [0, 1]; `None` sem nenhum logprob válido."""
    valores = [math.exp(min(0.0, lp)) for lp in logprobs if lp is not None and not math.isnan(lp)]
    if not valores:
        return None
    return min(1.0, max(0.0, math.fsum(valores) / len(valores)))


def confiancas_por_linha(texto: str, tokens: Sequence[Token], linhas: Sequence[LinhaDoTexto]) -> list[float | None] | None:
    """Confiança de cada linha pelos tokens cujos bytes tocam a linha.

    Os tokens são localizados pelos bytes, não pelo texto decodificado, porque um
    token pode carregar só um pedaço de caractere multibyte. Devolve `None`
    quando os tokens não reconstituem o markdown (texto reescrito pelo worker).
    """
    alvo = texto.encode("utf-8")
    if not tokens or not alvo:
        return None
    junto = b"".join(token.bytes for token in tokens)
    deslocamento = junto.find(alvo)
    if deslocamento < 0:
        return None
    byte_do_code_point = [0] * (len(texto) + 1)
    acumulado = 0
    for indice, caractere in enumerate(texto):
        byte_do_code_point[indice] = acumulado
        acumulado += len(caractere.encode("utf-8"))
    byte_do_code_point[len(texto)] = acumulado

    intervalos: list[tuple[int, int, float | None]] = []
    posicao = 0
    for token in tokens:
        intervalos.append((posicao, posicao + len(token.bytes), token.logprob))
        posicao += len(token.bytes)

    resultado: list[float | None] = []
    primeiro = 0
    for linha in linhas:
        b_ini = byte_do_code_point[linha.ini] + deslocamento
        b_fim = byte_do_code_point[linha.fim] + deslocamento
        while primeiro < len(intervalos) and intervalos[primeiro][1] <= b_ini:
            primeiro += 1
        logprobs = []
        atual = primeiro
        while atual < len(intervalos) and intervalos[atual][0] < b_fim:
            if intervalos[atual][1] > intervalos[atual][0]:
                logprobs.append(intervalos[atual][2])
            atual += 1
        resultado.append(confianca(logprobs))
    return resultado


# --- caixa normalizada


def _caixa(x0: float, y0: float, x1: float, y1: float) -> Caixa | None:
    x, y = round(x0, CASAS), round(y0, CASAS)
    w, h = round(x1 - x0, CASAS), round(y1 - y0, CASAS)
    if w <= 0 or h <= 0:
        return None
    while x + w > 1:
        w = round(w - 10**-CASAS, CASAS)
    while y + h > 1:
        h = round(h - 10**-CASAS, CASAS)
    if w <= 0 or h <= 0:
        return None
    return (x, y, w, h)


def normalizar_caixa(pontos: Any, largura: float, altura: float) -> Caixa | None:
    """Retângulo envolvente do polígono do detector (pixels), recortado à imagem e normalizado."""
    if not largura or not altura or largura <= 0 or altura <= 0:
        return None
    try:
        xs = [float(ponto[0]) for ponto in pontos]
        ys = [float(ponto[1]) for ponto in pontos]
    except (TypeError, ValueError, IndexError):
        return None
    if len(xs) < 2 or not all(math.isfinite(v) for v in xs + ys):
        return None
    x0, x1 = (min(max(v, 0.0), largura) for v in (min(xs), max(xs)))
    y0, y1 = (min(max(v, 0.0), altura) for v in (min(ys), max(ys)))
    return _caixa(x0 / largura, y0 / altura, x1 / largura, y1 / altura)


def _uniao(caixas: Sequence[Caixa]) -> Caixa | None:
    x0 = min(c[0] for c in caixas)
    y0 = min(c[1] for c in caixas)
    x1 = max(c[0] + c[2] for c in caixas)
    y1 = max(c[1] + c[3] for c in caixas)
    return _caixa(x0, y0, min(x1, 1.0), min(y1, 1.0))


# --- ordem de leitura por cortes XY


def _maior_vao(indices: Sequence[int], caixas: Sequence[Caixa], eixo: int) -> tuple[float, float] | None:
    """Maior faixa livre no eixo (0 = x, 1 = y): (tamanho do vão, posição do corte)."""
    intervalos = sorted((caixas[i][eixo], caixas[i][eixo] + caixas[i][eixo + 2]) for i in indices)
    melhor = None
    fim = intervalos[0][1]
    for inicio, final in intervalos[1:]:
        if inicio > fim and (melhor is None or inicio - fim > melhor[0]):
            melhor = (inicio - fim, (inicio + fim) / 2)
        fim = max(fim, final)
    return melhor


def _cortar(indices: list[int], caixas: Sequence[Caixa], altura_y: float, altura_x: float) -> list[int]:
    if len(indices) <= 1:
        return indices
    candidatos = []
    vao_y = _maior_vao(indices, caixas, 1)
    if vao_y is not None:
        candidatos.append((vao_y[0] / altura_y, 1, vao_y[1]))
    vao_x = _maior_vao(indices, caixas, 0)
    if vao_x is not None:
        candidatos.append((vao_x[0] / altura_x, 0, vao_x[1]))
    if not candidatos:
        return sorted(indices, key=lambda i: (caixas[i][1], caixas[i][0]))
    _, eixo, corte = max(candidatos)
    antes = [i for i in indices if caixas[i][eixo] < corte]
    depois = [i for i in indices if caixas[i][eixo] >= corte]
    return _cortar(antes, caixas, altura_y, altura_x) + _cortar(depois, caixas, altura_y, altura_x)


def ordem_de_leitura(caixas: Sequence[Caixa], proporcao: float = 1.0) -> list[int]:
    """Índices das caixas na ordem de leitura: corta sempre no maior vão, medido em alturas de linha.

    `proporcao` é altura ÷ largura da imagem, para comparar vãos em x e em y na mesma escala.
    """
    if not caixas:
        return []
    altura = statistics.median(c[3] for c in caixas) or 1e-6
    return _cortar(list(range(len(caixas))), caixas, altura, altura * proporcao)


def _na_mesma_linha(a: Caixa, b: Caixa, proporcao: float) -> bool:
    """Mesma faixa vertical e perto em x: pedaços de uma linha que o detector partiu."""
    menor = min(a[3], b[3])
    sobreposicao = min(a[1] + a[3], b[1] + b[3]) - max(a[1], b[1])
    esquerda, direita = (a, b) if a[0] <= b[0] else (b, a)
    vao = direita[0] - (esquerda[0] + esquerda[2])
    limite = VAO_DA_LINHA_PARTIDA * max(a[3], b[3]) * proporcao
    return sobreposicao >= SOBREPOSICAO_DA_FAIXA * menor and vao <= limite


def _fundir_partidas(caixas: Sequence[Caixa], proporcao: float) -> list[Caixa]:
    """Junta as caixas de uma linha partida pelo detector antes da ordem de leitura.

    Fundir antes dos cortes XY evita que as metades de duas linhas seguidas, partidas na
    mesma altura, pareçam duas colunas.
    """
    fundidas = list(caixas)
    mudou = True
    while mudou:
        mudou = False
        for i in range(len(fundidas)):
            for j in range(i + 1, len(fundidas)):
                if _na_mesma_linha(fundidas[i], fundidas[j], proporcao):
                    unida = _uniao([fundidas[i], fundidas[j]])
                    if unida is not None:
                        fundidas[i] = unida
                        del fundidas[j]
                        mudou = True
                        break
            if mudou:
                break
    return fundidas


# --- alinhamento das linhas do texto às caixas

Reivindicacao = tuple[int, int, int]  # linha, primeira caixa, última caixa


def _continua_paragrafo(caixas: Sequence[Caixa], j0: int, j1: int, recuo: float, passo: float | None) -> bool:
    """A caixa `j1` continua o parágrafo de `j0` a `j1 - 1`: logo abaixo da anterior, alinhada
    à esquerda com a primeira, e toda linha antes da última quase tão larga quanto a maior."""
    acima, caixa = caixas[j1 - 1], caixas[j1]
    if not _coerente(acima, caixa, 0, passo, recuo) or caixa[1] < acima[1] + 0.5 * acima[3]:
        return False
    if abs(caixa[0] - caixas[j0][0]) > recuo:
        return False
    maior = max(c[2] for c in caixas[j0 : j1 + 1])
    return all(c[2] >= LARGURA_DO_PARAGRAFO * maior for c in caixas[j0:j1])


def _candidatos(
    comprimentos: Sequence[int], caixas: Sequence[Caixa], proporcao: float, passo: float | None
) -> dict[Reivindicacao, float]:
    """Densidade de cada casamento possível de uma linha com 1 a 8 caixas consecutivas empilhadas.

    A altura de referência é a mediana da página, não a de cada caixa: a altura que o
    detector dá a uma linha varia mais que a largura, e uma linha em fonte maior (título)
    só deixa de casar, o que é seguro.
    """
    candidatos: dict[Reivindicacao, float] = {}
    if not caixas:
        return candidatos
    altura = statistics.median(c[3] for c in caixas)
    # Descarta de saída o que nenhuma das duas passadas aceitaria: a densidade estimada fica a
    # no máximo TOLERANCIA_INICIAL da nominal, e o casamento final a no máximo TOLERANCIA dela.
    limite = TOLERANCIA_INICIAL + TOLERANCIA
    for i, comprimento in enumerate(comprimentos):
        if comprimento <= 0:
            continue
        for j0 in range(len(caixas)):
            soma_largura = 0.0
            for j1 in range(j0, min(len(caixas), j0 + MAX_CAIXAS_POR_LINHA)):
                caixa = caixas[j1]
                if j1 > j0 and not _continua_paragrafo(caixas, j0, j1, RECUO_MAXIMO * altura * proporcao, passo):
                    break
                soma_largura += caixa[2]
                densidade = soma_largura / (comprimento * altura * proporcao)
                if abs(math.log(densidade / DENSIDADE_NOMINAL)) <= limite:
                    candidatos[(i, j0, j1)] = densidade
    return candidatos


def _passo_vertical(caixas: Sequence[Caixa]) -> float | None:
    """Distância típica entre o topo de uma linha e o da seguinte na mesma coluna.

    Usa as distâncias perto da menor: as linhas que faltam no detector e os espaços entre
    parágrafos só aumentam a distância, nunca a diminuem, e podem ser maioria na página.
    """
    passos = sorted(
        b[1] - a[1]
        for a, b in pairwise(caixas)
        if b[1] >= a[1] + 0.5 * a[3] and min(a[0] + a[2], b[0] + b[2]) > max(a[0], b[0])
    )
    if not passos:
        return None
    return statistics.median(p for p in passos if p <= 1.3 * passos[0])


def _coerente(acima: Caixa, abaixo: Caixa, puladas: int, passo: float | None, recuo: float) -> bool:
    """A caixa de baixo segue a de cima no mesmo bloco de texto: margem esquerda parecida e
    distância vertical que casa com o número de linhas do texto entre elas."""
    if abs(abaixo[0] - acima[0]) > recuo:
        return False
    if passo is None:
        return True
    if not min(acima[0] + acima[2], abaixo[0] + abaixo[2]) > max(acima[0], abaixo[0]) or abaixo[1] <= acima[1]:
        return False
    razao = (abaixo[1] - acima[1]) / passo
    return puladas + 0.5 <= razao <= puladas + 1 + FOLGA_DO_PARAGRAFO


def _resolver(
    n: int,
    blocos: Sequence[Caixa],
    candidatos: Mapping[Reivindicacao, float],
    densidade: float,
    tolerancia: float,
    *,
    filtrar: bool,
    passo: float | None,
    recuo: float,
    max_caixas: int = MAX_CAIXAS_POR_LINHA,
) -> list[Reivindicacao]:
    """Programação dinâmica monótona entre linhas do texto e caixas na ordem de leitura.

    Um casamento segue o anterior de graça quando a distância vertical entre as caixas
    casa com as linhas puladas no texto (mesma coluna); senão, paga um recomeço. Assim,
    uma caixa que falta no detector não empurra as linhas seguintes para a caixa da
    vizinha. Devolve os casamentos da solução ótima; com `filtrar`, só os que nenhuma
    solução quase ótima contradiz (outra caixa para a linha, ou a caixa para outra linha).
    """
    m = len(blocos)
    pulo_de_caixa = FRACAO_DO_PULO_DE_CAIXA * tolerancia
    pulo_de_linha = tolerancia - pulo_de_caixa
    recomeco = CUSTO_DE_RECOMECO
    reivindicacoes: list[Reivindicacao] = []
    custos: list[float] = []
    for (i, j0, j1), d in sorted(candidatos.items()):
        if j1 - j0 >= max_caixas:
            continue
        custo = abs(math.log(d / densidade))
        if custo <= tolerancia:
            reivindicacoes.append((i, j0, j1))
            custos.append(custo + CUSTO_DA_CAIXA_EXTRA * (j1 - j0))
    if not reivindicacoes:
        return []
    por_linha: dict[int, list[int]] = {}
    por_fim: dict[tuple[int, int], list[int]] = {}
    por_inicio: dict[tuple[int, int], list[int]] = {}
    for k, (i, j0, j1) in enumerate(reivindicacoes):
        por_linha.setdefault(i, []).append(k)
        por_fim.setdefault((i, j1), []).append(k)
        por_inicio.setdefault((i, j0), []).append(k)

    coerencias: dict[tuple[int, int, int], bool] = {}

    def segue(acima: int, abaixo: int, puladas: int) -> bool:
        chave = (acima, abaixo, puladas)
        if chave not in coerencias:
            coerencias[chave] = _coerente(blocos[acima], blocos[abaixo], puladas, passo, recuo)
        return coerencias[chave]

    infinito = math.inf
    a, b = pulo_de_linha, pulo_de_caixa
    frente = [infinito] * len(reivindicacoes)
    # minimo_antes[j]: menor `frente - a·i - b·j1` das linhas já vistas com j1 < j (recomeço).
    minimo_antes = [infinito] * (m + 1)
    for i in range(n):
        for k in por_linha.get(i, ()):
            _, j0, j1 = reivindicacoes[k]
            melhor = custos[k] + a * i + b * j0
            if minimo_antes[j0] < infinito:
                melhor = min(melhor, custos[k] + recomeco + a * i + b * j0 - a - b + minimo_antes[j0])
            for anterior in range(max(0, i - MAX_LINHAS_PULADAS - 1), i):
                for fim in range(max(0, j0 - MAX_CAIXAS_PULADAS - 1), j0):
                    antes = por_fim.get((anterior, fim))
                    if antes and segue(fim, j0, i - anterior - 1):
                        pulos = a * (i - anterior - 1) + b * (j0 - fim - 1) + custos[k]
                        melhor = min(melhor, min(frente[q] for q in antes) + pulos)
            frente[k] = melhor
        linha_atual = [infinito] * m
        for k in por_linha.get(i, ()):
            _, _, j1 = reivindicacoes[k]
            linha_atual[j1] = min(linha_atual[j1], frente[k] - a * i - b * j1)
        corrente = infinito
        for j in range(1, m + 1):
            corrente = min(corrente, linha_atual[j - 1])
            minimo_antes[j] = min(minimo_antes[j], corrente)

    tras = [infinito] * len(reivindicacoes)
    # minimo_depois[j]: menor `custo + tras + a·i + b·j0` das linhas já vistas com j0 ≥ j.
    minimo_depois = [infinito] * (m + 2)
    for i in range(n - 1, -1, -1):
        for k in por_linha.get(i, ()):
            _, j0, j1 = reivindicacoes[k]
            melhor = a * (n - 1 - i) + b * (m - 1 - j1)
            if minimo_depois[j1 + 1] < infinito:
                melhor = min(melhor, recomeco - a * (i + 1) - b * (j1 + 1) + minimo_depois[j1 + 1])
            for seguinte in range(i + 1, min(n, i + MAX_LINHAS_PULADAS + 2)):
                for inicio in range(j1 + 1, min(m, j1 + MAX_CAIXAS_PULADAS + 2)):
                    depois = por_inicio.get((seguinte, inicio))
                    if depois and segue(j1, inicio, seguinte - i - 1):
                        pulos = a * (seguinte - i - 1) + b * (inicio - j1 - 1)
                        melhor = min(melhor, min(custos[q] + tras[q] for q in depois) + pulos)
            tras[k] = melhor
        linha_atual = [infinito] * (m + 1)
        for k in por_linha.get(i, ()):
            _, j0, _ = reivindicacoes[k]
            linha_atual[j0] = min(linha_atual[j0], custos[k] + tras[k] + a * i + b * j0)
        corrente = infinito
        for j in range(m, -1, -1):
            corrente = min(corrente, linha_atual[j])
            minimo_depois[j] = min(minimo_depois[j], corrente)

    passando = [f + t for f, t in zip(frente, tras)]
    otimo = min([a * n + b * m, *passando])
    no_otimo = [k for k, valor in enumerate(passando) if valor <= otimo + 1e-9]
    if not filtrar:
        return [reivindicacoes[k] for k in no_otimo]
    quase_otimos = [reivindicacoes[k] for k, valor in enumerate(passando) if valor <= otimo + MARGEM_DE_AMBIGUIDADE]
    aceitos = []
    for k in no_otimo:
        linha, j0, j1 = reivindicacoes[k]
        contradito = any(
            (outra, x, y) != (linha, j0, j1) and (outra == linha or (x <= j1 and y >= j0)) for outra, x, y in quase_otimos
        )
        if not contradito:
            aceitos.append((linha, j0, j1))
    # Defesa final: dois casamentos aceitos nunca se cruzam na ordem de leitura.
    cruzados = {r for r in aceitos for s in aceitos if r != s and (r[0] < s[0]) != (r[1] < s[1])}
    return [r for r in aceitos if r not in cruzados]


def _passo_do_texto(casados: Sequence[Reivindicacao], blocos: Sequence[Caixa]) -> float | None:
    """Passo de linha medido pelo texto: distância vertical entre caixas casadas dividida
    pelas linhas do texto entre elas, na mesma coluna."""
    razoes = []
    for (i_a, _, j_a), (i_b, j_b, _) in pairwise(casados):
        acima, abaixo = blocos[j_a], blocos[j_b]
        mesma_coluna = min(acima[0] + acima[2], abaixo[0] + abaixo[2]) > max(acima[0], abaixo[0])
        if 1 <= i_b - i_a <= MAX_LINHAS_PULADAS + 1 and mesma_coluna and abaixo[1] > acima[1]:
            razoes.append((abaixo[1] - acima[1]) / (i_b - i_a))
    return statistics.median(razoes) if len(razoes) >= 2 else None


def alinhar(
    conteudos: Sequence[str],
    caixas: Sequence[Caixa],
    *,
    tabela: Sequence[bool] | None = None,
    proporcao: float = 1.0,
) -> list[Caixa | None]:
    """A caixa de cada linha do texto, ou `None` quando não alinha com segurança."""
    n = len(conteudos)
    resultado: list[Caixa | None] = [None] * n
    if not n or not caixas:
        return resultado
    tabela = tabela if tabela is not None else [False] * n
    fundidas = _fundir_partidas(caixas, proporcao)
    blocos = [fundidas[i] for i in ordem_de_leitura(fundidas, proporcao)]
    comprimentos = [0 if tabela[i] else comprimento_visivel(conteudos[i]) for i in range(n)]
    elegiveis = sum(1 for c in comprimentos if c > 0)
    if len(blocos) < COBERTURA_MINIMA * elegiveis:
        # Detector achou bem menos caixas que linhas: a geometria não basta para casar com segurança.
        return resultado
    passo = _passo_vertical(blocos)
    recuo = RECUO_MAXIMO * statistics.median(c[3] for c in blocos) * proporcao
    candidatos = _candidatos(comprimentos, blocos, proporcao, passo)
    if not candidatos:
        return resultado
    # Primeira passada: só caixas únicas e tolerância larga, para estimar a densidade e o passo.
    previa = _resolver(
        n, blocos, candidatos, DENSIDADE_NOMINAL, TOLERANCIA_INICIAL, filtrar=False, max_caixas=1, passo=passo, recuo=recuo
    )
    if not previa:
        return resultado
    densidade = statistics.median(candidatos[r] for r in previa)
    passo_do_texto = _passo_do_texto(sorted(previa), blocos)
    if passo_do_texto is not None:
        passo = passo_do_texto
        candidatos = _candidatos(comprimentos, blocos, proporcao, passo)
    for linha, j0, j1 in _resolver(n, blocos, candidatos, densidade, TOLERANCIA, filtrar=True, passo=passo, recuo=recuo):
        resultado[linha] = _uniao(blocos[j0 : j1 + 1])
    return resultado


def montar_linhas(
    texto: str,
    tokens: Sequence[Token] | None,
    poligonos: Sequence[Any] | None,
    largura: float,
    altura: float,
) -> list[dict[str, Any]]:
    """Linhas `{ini, fim, caixa, confianca}` em code points; `poligonos=None` deixa todas sem caixa."""
    segmentos = segmentar(texto)
    if not segmentos:
        return []
    confiancas = confiancas_por_linha(texto, tokens or (), segmentos)
    if confiancas is None:
        return []
    caixas_por_linha: list[Caixa | None] = [None] * len(segmentos)
    if poligonos is not None:
        try:
            caixas = [c for c in (normalizar_caixa(p, largura, altura) for p in poligonos) if c is not None]
            caixas_por_linha = alinhar(
                [texto[s.ini : s.fim] for s in segmentos],
                caixas,
                tabela=[s.tabela for s in segmentos],
                proporcao=altura / largura if largura else 1.0,
            )
        except Exception as erro:  # noqa: BLE001 — o alinhamento não derruba a página (PR-003)
            registro.warning("alinhamento_falhou tipo=%s", type(erro).__name__)
    return [
        {"ini": s.ini, "fim": s.fim, "caixa": list(caixa) if caixa else None, "confianca": c}
        for s, caixa, c in zip(segmentos, caixas_por_linha, confiancas)
        if c is not None
    ]


# --- detector em paralelo com a geração, com teto


@dataclass(frozen=True)
class ConfigDetector:
    ligado: bool = True
    teto_s: float = TETO_PADRAO_MS / 1000
    dispositivo: str = DISPOSITIVO_DO_DETECTOR


_LIGADO = {"1", "true", "sim", "ligado"}
_DESLIGADO = {"0", "false", "nao", "não", "desligado"}


def configuracao_do_detector(ambiente: Mapping[str, str]) -> ConfigDetector:
    """Lê `FUAD_OCR_DETECTOR_LIGADO` e `FUAD_OCR_DETECTOR_TETO_MS`; erro cita só o nome da variável."""
    bruto = (ambiente.get("FUAD_OCR_DETECTOR_LIGADO") or "1").strip().lower()
    if bruto not in _LIGADO | _DESLIGADO:
        raise ErroDeConfiguracao("FUAD_OCR_DETECTOR_LIGADO")
    teto = (ambiente.get("FUAD_OCR_DETECTOR_TETO_MS") or str(TETO_PADRAO_MS)).strip()
    if not teto.isdigit() or not 0 < int(teto) <= TETO_MAXIMO_MS:
        raise ErroDeConfiguracao("FUAD_OCR_DETECTOR_TETO_MS")
    return ConfigDetector(ligado=bruto in _LIGADO, teto_s=int(teto) / 1000)


@dataclass(frozen=True)
class PaginaComLinhas:
    texto: str
    linhas: list[dict[str, Any]]


Gerar = Callable[[], Awaitable[tuple[str, Sequence[Token] | None]]]
Detectar = Callable[[], Awaitable[Sequence[Any]]]


async def _detectar_com_teto(detectar: Detectar, teto_s: float) -> Sequence[Any] | None:
    try:
        return await asyncio.wait_for(detectar(), teto_s)
    except TimeoutError:
        registro.warning("detector_passou_do_teto teto_ms=%d", int(teto_s * 1000))
    except Exception as erro:  # noqa: BLE001 — a mensagem pode trazer conteúdo; só o tipo é registrado
        registro.warning("detector_falhou tipo=%s", type(erro).__name__)
    return None


async def ler_pagina_com_linhas(
    gerar: Gerar, detectar: Detectar, *, largura: float, altura: float, config: ConfigDetector
) -> PaginaComLinhas:
    """Gera o texto e detecta as linhas ao mesmo tempo; o detector nunca atrasa a página além do teto.

    O adaptador do worker passa `gerar` (vLLM com `logprobs`) e `detectar`
    (PP-OCRv6 det em `DISPOSITIVO_DO_DETECTOR`, numa thread).
    """
    deteccao = asyncio.ensure_future(_detectar_com_teto(detectar, config.teto_s)) if config.ligado else None
    try:
        texto, tokens = await gerar()
    except BaseException:
        if deteccao is not None:
            deteccao.cancel()
        raise
    poligonos = await deteccao if deteccao is not None else None
    # O alinhamento é CPU pura (décimos de segundo numa página densa): fora do laço de eventos.
    linhas = await asyncio.to_thread(montar_linhas, texto, tokens, poligonos, largura, altura)
    return PaginaComLinhas(texto, linhas)
