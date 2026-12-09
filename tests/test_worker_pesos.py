"""Pesos com hash fixo e memória da GPU na subida do worker.

Os pesos são arquivos pequenos falsos; a saída do `nvidia-smi` é sintética. Nada
aqui exige GPU.
"""

from __future__ import annotations

import hashlib
import os
import subprocess
import sys

import pytest
from hypothesis import HealthCheck, given, settings
from hypothesis import strategies as st

from apoio_worker import ARQUIVOS_DOS_PESOS, ambiente_worker, manifesto_de, pesos_falsos


def preparo(ambiente: dict[str, str]) -> subprocess.CompletedProcess:
    return subprocess.run(
        [sys.executable, "-m", "fuad_ocr.worker.preparo"],
        capture_output=True,
        text=True,
        env={**{k: v for k, v in os.environ.items() if not k.startswith("FUAD_OCR_")}, **ambiente},
    )


def test_pesos_com_hash_diferente_impedem_a_subida(tmp_path):
    from fuad_ocr.worker.pesos import PesosDivergentes, conferir_pesos

    pesos, ancora = pesos_falsos(tmp_path)
    assert conferir_pesos(pesos, ancora) == ancora
    (pesos / "lightonocr" / "model.safetensors").write_bytes(b"\x00" * 4096 + b"pesos-ALTERADOS")
    with pytest.raises(PesosDivergentes) as erro:
        conferir_pesos(pesos, ancora)
    assert erro.value.arquivo == "lightonocr/model.safetensors"
    assert "ALTERADOS" not in str(erro.value)

    # O worker não sobe: o `preparo` sai com 3 e cita só o arquivo; o adaptador também recusa.
    resultado = preparo(ambiente_worker(pesos, ancora))
    assert resultado.returncode == 3
    assert "pesos_divergentes arquivo=lightonocr/model.safetensors" in resultado.stderr
    from fuad_ocr.worker.__main__ import main

    servidos = []
    assert main(ambiente_worker(pesos, ancora), servir=lambda app, config: servidos.append(app)) == 3
    assert servidos == []


@pytest.mark.parametrize(
    ("estrago", "arquivo"),
    [
        (lambda p: (p / "lightonocr" / "tokenizer.json").unlink(), "lightonocr/tokenizer.json"),
        (lambda p: (p / "lightonocr" / "extra.bin").write_bytes(b"sobra"), "lightonocr/extra.bin"),
        (lambda p: (p / "detector" / "ligacao").symlink_to("/etc/hosts"), "detector/ligacao"),
        (lambda p: (p / "SHA256SUMS").write_bytes(b"0" * 64 + b"  lightonocr/config.json\n"), "SHA256SUMS"),
    ],
)
def test_arquivo_ausente_a_mais_ligacao_ou_manifesto_alterado(tmp_path, estrago, arquivo):
    from fuad_ocr.worker.pesos import PesosDivergentes, conferir_pesos

    pesos, ancora = pesos_falsos(tmp_path)
    estrago(pesos)
    with pytest.raises(PesosDivergentes) as erro:
        conferir_pesos(pesos, ancora)
    assert erro.value.arquivo == arquivo


@settings(max_examples=60, deadline=None, suppress_health_check=[HealthCheck.function_scoped_fixture])
@given(nome=st.sampled_from(sorted(ARQUIVOS_DOS_PESOS)), posicao=st.integers(min_value=0, max_value=10_000), byte=st.integers(0, 255))
def test_qualquer_byte_trocado_aponta_o_arquivo(tmp_path_factory, nome, posicao, byte):
    from fuad_ocr.worker.pesos import PesosDivergentes, conferir_pesos

    pesos, ancora = pesos_falsos(tmp_path_factory.mktemp("pesos"))
    caminho = pesos / nome
    dados = bytearray(caminho.read_bytes())
    posicao %= len(dados)
    if dados[posicao] == byte:
        byte = (byte + 1) % 256
    dados[posicao] = byte
    caminho.write_bytes(bytes(dados))
    with pytest.raises(PesosDivergentes) as erro:
        conferir_pesos(pesos, ancora)
    assert erro.value.arquivo == nome


def test_manifesto_gerado_e_a_ancora_sao_estaveis(tmp_path):
    from fuad_ocr.worker.pesos import conferir_pesos, gerar_manifesto

    pesos, ancora = pesos_falsos(tmp_path)
    (pesos / "SHA256SUMS").unlink()
    texto = gerar_manifesto(pesos)
    assert texto.encode() == manifesto_de(ARQUIVOS_DOS_PESOS)
    (pesos / "SHA256SUMS").write_text(texto, encoding="utf-8")
    assert hashlib.sha256(texto.encode()).hexdigest() == ancora
    assert conferir_pesos(pesos, ancora) == conferir_pesos(pesos, ancora.upper()) == ancora


NVIDIA_SMI_LIVRE = "8188, 412\n"
NVIDIA_SMI_OCUPADA = "8188, 3120\n"


def test_gpu_ocupada_por_outro_processo_falha_de_forma_clara(tmp_path):
    from fuad_ocr.worker.gpu import MemoriaGpuInsuficiente, conferir_memoria, ler_memoria
    from fuad_ocr.worker.preparo import main

    assert ler_memoria(NVIDIA_SMI_OCUPADA) == (8188, 3120)
    with pytest.raises(MemoriaGpuInsuficiente) as erro:
        conferir_memoria(NVIDIA_SMI_OCUPADA, 0.85)
    assert erro.value.livre_mib == 5068 and erro.value.necessaria_mib == 6960
    assert conferir_memoria(NVIDIA_SMI_LIVRE, 0.85) == (7776, 6960)

    pesos, ancora = pesos_falsos(tmp_path)
    ambiente = ambiente_worker(pesos, ancora)
    saidas: list[str] = []
    ocupada = main(ambiente, executar=lambda argv: (0, NVIDIA_SMI_OCUPADA), escrever=saidas.append)
    assert ocupada == 4 and any("memoria_gpu_insuficiente" in s for s in saidas)
    assert main(ambiente, executar=lambda argv: (0, NVIDIA_SMI_LIVRE), escrever=saidas.append) == 0
    sem_gpu = main(ambiente, executar=lambda argv: (127, ""), escrever=saidas.append)
    assert sem_gpu == 5 and any("gpu_indisponivel" in s for s in saidas)
    # A consulta é só de leitura e pede exatamente memória total e usada.
    argvs = []
    main(ambiente, executar=lambda argv: (argvs.append(argv), (0, NVIDIA_SMI_LIVRE))[1], escrever=saidas.append)
    assert argvs == [["nvidia-smi", "--query-gpu=memory.total,memory.used", "--format=csv,noheader,nounits"]]
