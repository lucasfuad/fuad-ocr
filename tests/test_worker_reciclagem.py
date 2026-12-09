"""Reciclagem do adaptador do worker.

O adaptador conta as páginas e lê a própria memória no cgroup. Ao chegar a N páginas
ou à memória alta, só marca a reciclagem como pendente; o processo sai, para o Docker
religá-lo, quando não há página em andamento e o worker ficou quieto pelo tempo de
ociosidade. Com a memória crítica, recusa página nova (`503`) até as em andamento
acabarem. O vLLM é o falso de `apoio_worker`, o relógio é controlado pelo teste e
nenhuma imagem é real.
"""

from __future__ import annotations

import asyncio
import logging
from pathlib import Path

import pytest

from apoio_worker import VllmFalso, ambiente_worker, pagina, pesos_falsos
from fuad_ocr.configuracao import ErroDeConfiguracao

MARCADOR = "MARCADOR-UNICO-RECICLAGEM-5c1d"


class Relogio:
    def __init__(self) -> None:
        self.agora = 1000.0

    def __call__(self) -> float:
        return self.agora


class Memoria:
    """Fração de memória do cgroup que o teste controla (`None` = sem limite conhecido)."""

    def __init__(self, fracao: float | None = 0.10) -> None:
        self.fracao = fracao

    def __call__(self) -> float | None:
        return self.fracao


def montar(tmp_path: Path, vllm: VllmFalso, *, memoria: Memoria | None = None, **extra: str):
    """Adaptador real com a reciclagem controlada; devolve (cliente, reciclagem, relógio, encerramentos)."""
    import httpx

    from fuad_ocr.worker.aplicacao import criar_aplicacao
    from fuad_ocr.worker.configuracao import carregar_worker
    from fuad_ocr.worker.motor import MotorVllm
    from fuad_ocr.worker.pesos import conferir_pesos
    from fuad_ocr.worker.reciclagem import Reciclagem

    pesos, ancora = pesos_falsos(tmp_path)
    config = carregar_worker(ambiente_worker(pesos, ancora, **extra))
    conferir_pesos(config.pesos_dir, config.pesos_sha256, config.pesos_manifesto)
    motor = MotorVllm(config.vllm_url, config.modelo, max_tokens=config.max_tokens, prazo_s=config.prazo_s, transporte=vllm.transporte())
    relogio = Relogio()
    encerramentos: list[str] = []
    reciclagem = Reciclagem(
        config.reciclagem, medir_memoria=memoria or Memoria(), relogio=relogio, encerrar=lambda: encerramentos.append("sair")
    )
    app = criar_aplicacao(config, motor, None, pesos_sha256=ancora, reciclagem=reciclagem)
    cliente = httpx.AsyncClient(transport=httpx.ASGITransport(app=app, client=("198.51.100.203", 41234)), base_url="http://192.0.2.2:8100")
    return cliente, reciclagem, relogio, encerramentos


async def enviar(cliente, rotulo: str = "pagina-sintetica"):
    corpo, cabecalhos = pagina(rotulo=rotulo)
    return await cliente.post("/v1/pagina", content=corpo, headers=cabecalhos)


async def esperar_em_andamento(reciclagem, quantos: int) -> None:
    for _ in range(200):
        if reciclagem.em_andamento == quantos:
            return
        await asyncio.sleep(0.005)
    raise AssertionError(f"em_andamento não chegou a {quantos}")


async def test_job_em_andamento_nunca_e_derrubado_pela_reciclagem(tmp_path):
    vllm = VllmFalso(comportamentos={"lenta": {"atraso": 0.3}})
    cliente, reciclagem, relogio, encerramentos = montar(
        tmp_path, vllm, FUAD_OCR_RECICLAR_PAGINAS="1", FUAD_OCR_RECICLAR_OCIOSO_S="30"
    )
    assert (await enviar(cliente)).status_code == 200
    assert reciclagem.pendente == "paginas"
    assert encerramentos == []

    lenta = asyncio.create_task(enviar(cliente, "lenta"))
    await esperar_em_andamento(reciclagem, 1)
    for salto in (31.0, 300.0, 3600.0):  # muito além da ociosidade: a página na mão segura a saída
        relogio.agora += salto
        reciclagem.avaliar()
        assert encerramentos == []
        assert not reciclagem.reciclando
    resposta = await lenta
    assert resposta.status_code == 200
    assert "Primeira linha" in resposta.json()["texto"]

    reciclagem.avaliar()  # a página acabou agora: ainda falta a ociosidade
    assert encerramentos == []
    relogio.agora += 30.0
    reciclagem.avaliar()
    assert encerramentos == ["sair"]
    assert reciclagem.reciclando
    reciclagem.avaliar()
    assert encerramentos == ["sair"], "a saída é pedida uma vez só"


async def test_pagina_que_chega_durante_a_ociosidade_adia_a_reciclagem(tmp_path):
    cliente, reciclagem, relogio, encerramentos = montar(
        tmp_path, VllmFalso(), FUAD_OCR_RECICLAR_PAGINAS="2", FUAD_OCR_RECICLAR_OCIOSO_S="30"
    )
    assert (await enviar(cliente)).status_code == 200
    assert reciclagem.pendente is None
    assert (await enviar(cliente)).status_code == 200
    assert reciclagem.pendente == "paginas"
    relogio.agora += 20.0
    reciclagem.avaliar()
    assert encerramentos == []
    assert (await enviar(cliente)).status_code == 200, "pendente não recusa página: só espera a ociosidade"
    relogio.agora += 25.0  # 45 s da segunda página, 25 s da terceira
    reciclagem.avaliar()
    assert encerramentos == []
    relogio.agora += 5.0
    reciclagem.avaliar()
    assert encerramentos == ["sair"]


async def test_memoria_alta_marca_pendente_e_espera_a_ociosidade(tmp_path, caplog):
    memoria = Memoria(0.10)
    vllm = VllmFalso(comportamentos={"lenta": {"atraso": 0.3}})
    cliente, reciclagem, relogio, encerramentos = montar(
        tmp_path, vllm, memoria=memoria, FUAD_OCR_RECICLAR_MEMORIA="0.70", FUAD_OCR_RECICLAR_OCIOSO_S="30"
    )
    caplog.set_level(logging.INFO)
    lenta = asyncio.create_task(enviar(cliente, f"lenta {MARCADOR}"))
    await esperar_em_andamento(reciclagem, 1)
    memoria.fracao = 0.72
    reciclagem.avaliar()
    assert reciclagem.pendente == "memoria"
    relogio.agora += 600.0
    reciclagem.avaliar()
    assert encerramentos == []
    assert (await lenta).status_code == 200
    relogio.agora += 30.0
    reciclagem.avaliar()
    assert encerramentos == ["sair"]
    registros = "\n".join(r.getMessage() for r in caplog.records)
    assert "reciclagem_pendente motivo=memoria" in registros
    assert "reciclagem motivo=memoria" in registros
    assert MARCADOR not in registros and "Primeira linha" not in registros


async def test_memoria_critica_recusa_pagina_nova_e_sai_quando_as_em_andamento_acabam(tmp_path):
    memoria = Memoria(0.10)
    vllm = VllmFalso(comportamentos={"lenta": {"atraso": 0.3}})
    cliente, reciclagem, relogio, encerramentos = montar(
        tmp_path, vllm, memoria=memoria, FUAD_OCR_RECICLAR_MEMORIA="0.70", FUAD_OCR_RECICLAR_MEMORIA_CRITICA="0.85"
    )
    lenta = asyncio.create_task(enviar(cliente, "lenta"))
    await esperar_em_andamento(reciclagem, 1)
    memoria.fracao = 0.90
    reciclagem.avaliar()
    assert reciclagem.pendente == "memoria_critica"
    recusada = await enviar(cliente)
    assert recusada.status_code == 503
    assert recusada.json()["erro"] == "motor_indisponivel"
    assert recusada.headers["retry-after"]
    assert encerramentos == [], "a página em andamento segura a saída mesmo com a memória crítica"
    resposta = await lenta
    assert resposta.status_code == 200
    assert encerramentos == ["sair"], "na memória crítica, a saída não espera a ociosidade"
    assert len(vllm.pedidos) == 1, "a página recusada não chegou ao modelo"


async def test_depois_de_pedir_a_saida_toda_pagina_nova_leva_503(tmp_path):
    cliente, reciclagem, relogio, encerramentos = montar(
        tmp_path, VllmFalso(), FUAD_OCR_RECICLAR_PAGINAS="1", FUAD_OCR_RECICLAR_OCIOSO_S="30"
    )
    assert (await enviar(cliente)).status_code == 200
    relogio.agora += 30.0
    reciclagem.avaliar()
    assert encerramentos == ["sair"]
    resposta = await enviar(cliente)
    assert resposta.status_code == 503
    assert resposta.json()["erro"] == "motor_indisponivel"
    assert reciclagem.paginas == 1 and reciclagem.em_andamento == 0


async def test_sem_pendencia_o_worker_ocioso_nao_reinicia(tmp_path):
    cliente, reciclagem, relogio, encerramentos = montar(tmp_path, VllmFalso(), FUAD_OCR_RECICLAR_PAGINAS="5")
    for _ in range(4):
        assert (await enviar(cliente)).status_code == 200
    relogio.agora += 86_400.0
    reciclagem.avaliar()
    assert reciclagem.pendente is None
    assert encerramentos == []


async def test_pagina_recusada_antes_do_processamento_nao_conta(tmp_path):
    cliente, reciclagem, _, _ = montar(tmp_path, VllmFalso(), FUAD_OCR_RECICLAR_PAGINAS="1")
    corpo, cabecalhos = pagina()
    cabecalhos["authorization"] = "Bearer errado"
    assert (await cliente.post("/v1/pagina", content=corpo, headers=cabecalhos)).status_code == 401
    assert reciclagem.paginas == 0 and reciclagem.pendente is None and reciclagem.em_andamento == 0


async def test_vigia_avalia_sozinha_e_pede_a_saida_sem_novo_pedido(tmp_path):
    from fuad_ocr.worker.reciclagem import ConfigReciclagem, Reciclagem

    memoria = Memoria(0.95)
    saiu = asyncio.Event()
    reciclagem = Reciclagem(
        ConfigReciclagem(paginas=0, memoria=0.7, memoria_critica=0.85, ocioso_s=30.0, intervalo_s=0.01),
        medir_memoria=memoria,
        encerrar=saiu.set,
    )
    vigia = asyncio.create_task(reciclagem.vigiar())
    await asyncio.wait_for(saiu.wait(), timeout=2)
    vigia.cancel()
    assert reciclagem.pendente == "memoria_critica"


def test_configuracao_padrao_e_variaveis():
    from fuad_ocr.worker.reciclagem import ConfigReciclagem, carregar_reciclagem

    padrao = carregar_reciclagem({})
    assert padrao == ConfigReciclagem()
    assert padrao.paginas > 0 and 0 < padrao.memoria < padrao.memoria_critica < 1 and padrao.ocioso_s > 0
    lida = carregar_reciclagem(
        {
            "FUAD_OCR_RECICLAR_PAGINAS": "250",
            "FUAD_OCR_RECICLAR_MEMORIA": "0.6",
            "FUAD_OCR_RECICLAR_MEMORIA_CRITICA": "0.8",
            "FUAD_OCR_RECICLAR_OCIOSO_S": "45",
        }
    )
    assert (lida.paginas, lida.memoria, lida.memoria_critica, lida.ocioso_s) == (250, 0.6, 0.8, 45.0)
    desligada = carregar_reciclagem({"FUAD_OCR_RECICLAR_PAGINAS": "0", "FUAD_OCR_RECICLAR_MEMORIA": "0"})
    assert desligada.paginas == 0 and desligada.memoria == 0


@pytest.mark.parametrize(
    ("nome", "valor"),
    [
        ("FUAD_OCR_RECICLAR_PAGINAS", "-1"),
        ("FUAD_OCR_RECICLAR_PAGINAS", "muitas"),
        ("FUAD_OCR_RECICLAR_MEMORIA", "1.5"),
        ("FUAD_OCR_RECICLAR_MEMORIA", "-0.1"),
        ("FUAD_OCR_RECICLAR_MEMORIA_CRITICA", "0.5"),  # abaixo da memória alta
        ("FUAD_OCR_RECICLAR_OCIOSO_S", "0"),
        ("FUAD_OCR_RECICLAR_OCIOSO_S", "nan"),
    ],
)
def test_configuracao_invalida_impede_a_subida_citando_so_o_nome(nome, valor):
    from fuad_ocr.worker.reciclagem import carregar_reciclagem

    with pytest.raises(ErroDeConfiguracao) as erro:
        carregar_reciclagem({nome: valor})
    assert str(erro.value) == nome
    assert valor not in str(erro.value) or valor == nome


def test_carregar_worker_le_a_reciclagem(tmp_path):
    from fuad_ocr.worker.configuracao import carregar_worker

    pesos, ancora = pesos_falsos(tmp_path)
    config = carregar_worker(ambiente_worker(pesos, ancora, FUAD_OCR_RECICLAR_PAGINAS="123"))
    assert config.reciclagem.paginas == 123


def escrever_cgroup(raiz: Path, atual: str, maximo: str, inativo: int, anon: int = 100, shmem: int = 0) -> Path:
    raiz.mkdir(parents=True, exist_ok=True)
    (raiz / "memory.current").write_text(atual + "\n")
    (raiz / "memory.max").write_text(maximo + "\n")
    (raiz / "memory.stat").write_text(f"anon {anon}\nfile 200\nactive_file 10\ninactive_file {inativo}\nshmem {shmem}\n")
    return raiz


def test_memoria_lida_do_cgroup_sem_o_cache_de_arquivo(tmp_path):
    from fuad_ocr.worker.reciclagem import fracao_da_memoria

    giga = 1024**3
    raiz = escrever_cgroup(
        tmp_path / "cg", str(2 * giga + 512 * 1024**2), str(3 * giga), 512 * 1024**2, anon=2 * giga - 64 * 1024**2, shmem=64 * 1024**2
    )
    assert fracao_da_memoria(raiz) == pytest.approx(2 / 3)
    assert fracao_da_memoria(escrever_cgroup(tmp_path / "sem-limite", "100", "max", 0)) is None
    assert fracao_da_memoria(tmp_path / "inexistente") is None
    estragado = escrever_cgroup(tmp_path / "estragado", "300", "abc", 0)
    assert fracao_da_memoria(estragado) is None


def test_saida_da_reciclagem_tem_codigo_proprio(tmp_path):
    from fuad_ocr.worker.__main__ import CODIGO_RECICLAGEM, main

    pesos, ancora = pesos_falsos(tmp_path)
    vistos = []

    def servir(app, config, reciclagem):
        vistos.append(reciclagem.config.paginas)
        reciclagem.reciclar("paginas")

    assert main(ambiente_worker(pesos, ancora, FUAD_OCR_DETECTOR_LIGADO="0", FUAD_OCR_RECICLAR_PAGINAS="7"), servir=servir, esperar_rede=lambda host, limite: True) == CODIGO_RECICLAGEM
    assert vistos == [7]
    assert CODIGO_RECICLAGEM not in (0, 2, 3)

    def servir_sem_reciclar(app, config, reciclagem):
        return None

    assert main(ambiente_worker(pesos, ancora, FUAD_OCR_DETECTOR_LIGADO="0"), servir=servir_sem_reciclar, esperar_rede=lambda host, limite: True) == 0



def test_servidor_real_sai_quando_a_vigia_pede_a_reciclagem():
    import socket
    import threading
    import time
    from types import SimpleNamespace

    from fuad_ocr.worker.__main__ import _servir
    from fuad_ocr.worker.reciclagem import ConfigReciclagem, Reciclagem

    with socket.socket() as livre:
        livre.bind(("127.0.0.1", 0))
        porta = livre.getsockname()[1]

    async def app(scope, receive, send):  # nunca chamado: ninguém conecta
        raise AssertionError("pedido inesperado")

    memoria = Memoria(0.10)
    reciclagem = Reciclagem(
        ConfigReciclagem(paginas=0, memoria=0.7, memoria_critica=0.85, ocioso_s=30.0, intervalo_s=0.02),
        medir_memoria=memoria,
    )
    config = SimpleNamespace(escuta=SimpleNamespace(host="127.0.0.1", porta=porta))
    servidor = threading.Thread(target=_servir, args=(app, config, reciclagem), daemon=True)
    servidor.start()
    time.sleep(0.5)
    assert servidor.is_alive() and not reciclagem.reciclando
    memoria.fracao = 0.90
    servidor.join(timeout=5)
    assert not servidor.is_alive(), "o uvicorn não saiu depois do pedido da reciclagem"
    assert reciclagem.reciclando and reciclagem.pendente == "memoria_critica"


def test_cache_de_arquivo_ativo_da_subida_nao_conta_como_memoria(tmp_path):
    # Notebook, 30/11/2026: na subida, o hash dos pesos enche o cache de arquivo *ativo*; com
    # `memory.current - inactive_file`, o adaptador leu 0,71 com 0 páginas e se reciclou à toa.
    from fuad_ocr.worker.reciclagem import fracao_da_memoria

    mib = 1024**2
    raiz = tmp_path / "subida"
    raiz.mkdir()
    (raiz / "memory.max").write_text(str(3072 * mib) + "\n")
    (raiz / "memory.current").write_text(str(2200 * mib) + "\n")
    (raiz / "memory.stat").write_text(
        f"anon {300 * mib}\nfile {1900 * mib}\nactive_file {1850 * mib}\ninactive_file {50 * mib}\nshmem {10 * mib}\n"
    )
    assert fracao_da_memoria(raiz) == pytest.approx(310 / 3072)
