"""Cliente do worker: conexão curta vira 503 rápido; leitura longa não é cortada."""

import asyncio
import time

import pytest

ENDERECO_QUE_DESCARTA = "http://192.0.2.1:8090"


async def test_worker_que_nao_atende_vira_503_rapido():
    from fuad_ocr.cliente_worker import ClienteWorker
    from fuad_ocr.erros import ErroGateway

    cliente = ClienteWorker(ENDERECO_QUE_DESCARTA, "segredo", timeout_conexao_s=3)
    inicio = time.monotonic()
    with pytest.raises(ErroGateway) as erro:
        await cliente.enviar("/v1/paginas", prazo_s=120, content=b"pagina")
    assert time.monotonic() - inicio < 4
    assert erro.value.status == 503
    assert erro.value.codigo == "motor_indisponivel"
    assert "Retry-After" in erro.value.cabecalhos


async def test_leitura_longa_nao_e_cortada_pela_conexao_curta():
    from fuad_ocr.cliente_worker import ClienteWorker

    async def worker_lento(leitor, escritor):
        await leitor.readuntil(b"\r\n\r\n")
        await asyncio.sleep(1.5)
        corpo = b'{"paginas": [{"texto": "ok"}]}'
        escritor.write(
            b"HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: "
            + str(len(corpo)).encode()
            + b"\r\nConnection: close\r\n\r\n"
            + corpo
        )
        await escritor.drain()
        escritor.close()

    servidor = await asyncio.start_server(worker_lento, "127.0.0.1", 0)
    porta = servidor.sockets[0].getsockname()[1]
    async with servidor:
        cliente = ClienteWorker(f"http://127.0.0.1:{porta}", "segredo", timeout_conexao_s=0.5)
        resposta = await cliente.enviar("/v1/paginas", prazo_s=10, content=b"pagina")
    assert resposta.status_code == 200
    assert resposta.json() == {"paginas": [{"texto": "ok"}]}
