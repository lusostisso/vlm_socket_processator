import json
import re


DIRECOES = ("LEFT", "SLIGHT_LEFT", "CENTER", "SLIGHT_RIGHT", "RIGHT")
MAX_ELEMENTOS_POR_REGIAO = 3
_BLOCO_JSON = re.compile(r"\A```(?:json)?\s*(.*?)\s*```\Z", re.IGNORECASE | re.DOTALL)


class RespostaVLMInvalida(ValueError):
    pass


def _conteudo_json(resposta_vlm):
    if not isinstance(resposta_vlm, str) or not resposta_vlm.strip():
        raise RespostaVLMInvalida("A VLM retornou uma resposta vazia")

    conteudo = resposta_vlm.strip()
    bloco = _BLOCO_JSON.fullmatch(conteudo)
    return bloco.group(1).strip() if bloco else conteudo


def _validar_texto(valor, campo):
    if not isinstance(valor, str) or not valor.strip():
        raise RespostaVLMInvalida(f"O campo '{campo}' deve ser um texto não vazio")
    return valor.strip()


def _validar_regiao(direcao, elementos):
    if not isinstance(elementos, list) or len(elementos) > MAX_ELEMENTOS_POR_REGIAO:
        raise RespostaVLMInvalida(
            f"A região '{direcao}' deve conter uma lista de até "
            f"{MAX_ELEMENTOS_POR_REGIAO} elementos"
        )

    elementos_validados = []
    for indice, elemento in enumerate(elementos):
        elementos_validados.append(
            _validar_texto(elemento, f"regions.{direcao}[{indice}]")
        )

    return elementos_validados


def analisar_resposta_vlm(resposta_vlm):
    try:
        dados = json.loads(_conteudo_json(resposta_vlm))
    except json.JSONDecodeError as exc:
        raise RespostaVLMInvalida(f"A resposta da VLM não é um JSON válido: {exc.msg}") from exc

    if not isinstance(dados, dict):
        raise RespostaVLMInvalida("A resposta da VLM deve ser um objeto JSON")

    resumo = _validar_texto(dados.get("scene_summary"), "scene_summary")
    regioes_brutas = dados.get("regions")
    if not isinstance(regioes_brutas, dict):
        raise RespostaVLMInvalida("O campo 'regions' deve ser um objeto JSON")
    if set(regioes_brutas) != set(DIRECOES):
        raise RespostaVLMInvalida(
            "O campo 'regions' deve conter exatamente: " + ", ".join(DIRECOES)
        )

    regioes = {
        direcao: _validar_regiao(direcao, regioes_brutas[direcao])
        for direcao in DIRECOES
    }
    return {
        "scene_summary": resumo,
        "regions": regioes,
    }


def analisar_direcao_vlm(resposta_vlm):
    if not isinstance(resposta_vlm, str) or not resposta_vlm.strip():
        raise RespostaVLMInvalida("A VLM retornou uma direção vazia")

    conteudo = resposta_vlm.strip()
    bloco = _BLOCO_JSON.fullmatch(conteudo)
    if bloco:
        conteudo = bloco.group(1).strip()

    try:
        valor_json = json.loads(conteudo)
    except json.JSONDecodeError:
        valor_json = None

    if isinstance(valor_json, str):
        conteudo = valor_json
    elif isinstance(valor_json, dict) and isinstance(valor_json.get("direction"), str):
        conteudo = valor_json["direction"]

    conteudo = conteudo.strip().upper()
    encontradas = [
        direcao
        for direcao in DIRECOES
        if re.search(rf"(?<![A-Z_]){direcao}(?![A-Z_])", conteudo)
    ]
    if len(encontradas) != 1:
        raise RespostaVLMInvalida(
            "A decisão da VLM deve conter exatamente uma direção válida"
        )
    return encontradas[0]


def construir_evidencia(analise, direcao):
    elementos = analise["regions"][direcao]
    if elementos:
        return "; ".join(elementos)
    return analise["scene_summary"]