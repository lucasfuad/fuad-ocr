"""Token da pessoa no Painel SSO: licença assinada, audiência, status, feature e cache."""

import time

import pytest
from cryptography.hazmat.primitives.asymmetric.ed25519 import Ed25519PrivateKey

from conftest import TOKEN_INDEXADOR, ambiente_base, eco_da_identidade

TOKEN_PESSOA = "token-de-acesso-da-pessoa-1"


class TratadorContado:
    """Tratador de OCR que registra se o pedido chegou a ele."""

    def __init__(self):
        self.chamadas = 0

    async def __call__(self, pedido, identidade):
        self.chamadas += 1
        return await eco_da_identidade(pedido, identidade)


def bearer(token=TOKEN_PESSOA):
    return {"Authorization": f"Bearer {token}"}


async def test_token_da_pessoa_no_host_publico_vira_app_desktop(montar, painel):
    painel.emitir(TOKEN_PESSOA, contaId="escritorio-teste")
    _, publica = montar(tratador_ocr=eco_da_identidade)
    resposta = await publica.post("/v1/ocr", headers=bearer(), data={"metadados": '{"escritorio": "outro"}'})
    assert resposta.status_code == 200
    assert resposta.json() == {"consumidor": "app-desktop", "escritorio": "escritorio-teste", "origem": "pessoa"}


@pytest.mark.parametrize("problema", ["vencido", "assinatura", "emissora", "desconhecido"])
async def test_token_de_pessoa_invalido_vencido_ou_de_outra_emissora(montar, painel, problema):
    if problema == "vencido":
        painel.emitir(TOKEN_PESSOA, exp=int(time.time()) - 60)
    elif problema == "assinatura":
        outra = painel.chave
        painel.chave = Ed25519PrivateKey.generate()
        painel.emitir(TOKEN_PESSOA)
        painel.chave = outra
    elif problema == "emissora":
        painel.emitir(TOKEN_PESSOA, iss="https://painel-falso.exemplo")
    tratador = TratadorContado()
    _, publica = montar(tratador_ocr=tratador)
    resposta = await publica.post("/v1/ocr", headers=bearer(), content=b"pagina")
    assert resposta.status_code == 401
    assert resposta.json()["erro"] == "token_invalido"
    assert set(resposta.json()) == {"erro", "mensagem", "correlacao"}
    assert tratador.chamadas == 0


async def test_token_de_consumidor_nao_vale_no_host_publico(montar):
    interna, publica = montar(tratador_ocr=eco_da_identidade)
    resposta = await publica.post("/v1/ocr", headers=bearer(TOKEN_INDEXADOR))
    assert resposta.status_code == 401
    assert resposta.json()["erro"] == "token_invalido"
    assert (await interna.get("/v1/eu", headers=bearer(TOKEN_INDEXADOR))).status_code == 200


async def test_validacao_usa_o_cache_com_o_painel_fora(montar, painel):
    painel.emitir(TOKEN_PESSOA)
    painel.emitir("outro-token")
    _, publica = montar(tratador_ocr=eco_da_identidade)
    assert (await publica.post("/v1/ocr", headers=bearer())).status_code == 200
    chamadas = painel.chamadas_licenca
    painel.fora_do_ar = True
    repetido = await publica.post("/v1/ocr", headers=bearer())
    assert repetido.status_code == 200
    assert painel.chamadas_licenca == chamadas
    novo = await publica.post("/v1/ocr", headers=bearer("outro-token"))
    assert novo.status_code == 503
    assert novo.json()["erro"] == "validacao_indisponivel"


async def test_token_da_pessoa_na_entrada_interna_vira_app_web(montar, painel):
    painel.emitir(TOKEN_PESSOA, instalacaoId="inst-1", contaId="escritorio-teste")
    interna, _ = montar()
    resposta = await interna.get("/v1/eu", headers=bearer())
    assert resposta.status_code == 200
    assert resposta.json() == {"id": "app-web", "nome": "App web", "escritorio": "escritorio-teste"}
    assert TOKEN_PESSOA not in resposta.text


async def test_escritorio_do_token_prevalece_sobre_o_dos_metadados(montar, painel):
    painel.emitir(TOKEN_PESSOA, contaId="esc-a")
    interna, _ = montar(tratador_ocr=eco_da_identidade)
    resposta = await interna.post("/v1/ocr", headers=bearer(), data={"metadados": '{"escritorio": "esc-b"}'})
    assert resposta.json() == {"consumidor": "app-web", "escritorio": "esc-a", "origem": "pessoa"}
    assert "esc-b" not in resposta.text


@pytest.mark.parametrize(
    ("claims", "status", "erro"),
    [
        ({"aud": "fuad-gateway"}, 401, "token_invalido"),
        ({"instalacaoId": None}, 401, "token_invalido"),
        ({"instalacaoId": " "}, 401, "token_invalido"),
        ({"iss": "https://outro.example.com"}, 401, "token_invalido"),
        ({"exp": int(time.time()) - 1}, 401, "token_invalido"),
        ({"status": "suspensa"}, 403, "conta_nao_ativa"),
    ],
)
@pytest.mark.parametrize("entrada", ["interna", "publica"])
async def test_licenca_fora_das_regras_e_recusada(montar, painel, claims, status, erro, entrada):
    painel.emitir(TOKEN_PESSOA, **claims)
    tratador = TratadorContado()
    interna, publica = montar(tratador_ocr=tratador)
    cliente = interna if entrada == "interna" else publica
    resposta = await cliente.post("/v1/ocr", headers=bearer(), content=b"pagina")
    assert (resposta.status_code, resposta.json()["erro"]) == (status, erro)
    assert tratador.chamadas == 0


@pytest.mark.parametrize("entrada", ["interna", "publica"])
async def test_licenca_sem_a_feature_ocr_e_recusada(montar, painel, entrada):
    painel.emitir(TOKEN_PESSOA, features=["web", "memoria"])
    tratador = TratadorContado()
    interna, publica = montar(tratador_ocr=tratador)
    cliente = interna if entrada == "interna" else publica
    resposta = await cliente.post("/v1/ocr", headers=bearer(), content=b"pagina")
    assert resposta.status_code == 403
    assert resposta.json()["erro"] == "licenca_sem_ocr"
    assert set(resposta.json()) == {"erro", "mensagem", "correlacao"}
    assert tratador.chamadas == 0


async def test_nome_da_feature_vem_da_configuracao(montar, painel):
    from fuad_ocr.configuracao import carregar

    painel.emitir(TOKEN_PESSOA, features=["ocr"])
    interna, _ = montar(ambiente_base(FUAD_OCR_FEATURE_PAINEL="ocr-beta"))
    resposta = await interna.get("/v1/eu", headers=bearer())
    assert resposta.status_code == 403
    assert resposta.json()["erro"] == "licenca_sem_ocr"
    assert carregar(ambiente_base()).feature_painel == "ocr"


async def test_cache_de_licencas_e_limitado_e_expurga_as_vencidas(painel, monkeypatch):
    import httpx

    from fuad_ocr import painel as modulo
    from fuad_ocr.configuracao import carregar

    monkeypatch.setattr(modulo, "LICENCAS_EM_CACHE_MAXIMO", 3)
    agora = [1000.0]
    for i in range(5):
        painel.emitir(f"token-{i}", exp=int(time.time()) + 86400)
    validador = modulo.ValidadorDoPainel(
        carregar(ambiente_base(FUAD_OCR_LICENCA_CACHE_S="60")),
        httpx.AsyncClient(transport=painel.transporte()),
        relogio=lambda: agora[0],
    )
    for i in range(5):
        await validador.validar(f"token-{i}")
    assert len(validador._licencas) == 3
    agora[0] += 120
    painel.emitir("token-novo")
    await validador.validar("token-novo")
    await validador.validar("token-0")
    agora[0] += 1
    for i in range(3):
        painel.emitir(f"outro-{i}")
        await validador.validar(f"outro-{i}")
    assert len(validador._licencas) == 3


async def test_sem_servidor_de_licencas_o_token_da_pessoa_recebe_401(montar, painel):
    painel.emitir(TOKEN_PESSOA, contaId="escritorio-teste")
    ambiente = ambiente_base()
    for nome in ("FUAD_OCR_PAINEL_LICENCA_URL", "FUAD_OCR_PAINEL_JWKS_URL", "FUAD_OCR_PAINEL_EMISSOR"):
        ambiente.pop(nome)
    interna, _ = montar(ambiente)
    resposta = await interna.get("/v1/eu", headers=bearer())
    assert resposta.status_code == 401
    assert resposta.json()["erro"] == "token_invalido"
    assert painel.chamadas_licenca == 0 and painel.chamadas_jwks == 0
