import json
import re


DIRECOES = ("LEFT", "SLIGHT_LEFT", "CENTER", "SLIGHT_RIGHT", "RIGHT")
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


def analisar_resposta_vlm(resposta_vlm):
    try:
        dados = json.loads(_conteudo_json(resposta_vlm))
    except json.JSONDecodeError as exc:
        raise RespostaVLMInvalida(f"A resposta da VLM não é um JSON válido: {exc.msg}") from exc

    if not isinstance(dados, dict):
        raise RespostaVLMInvalida("A resposta da VLM deve ser um objeto JSON")

    if set(dados) != {"attention_object", "reason", "direction"}:
        raise RespostaVLMInvalida(
            "A resposta deve conter exatamente: attention_object, reason, direction"
        )

    objeto = dados["attention_object"]
    if objeto is not None:
        objeto = _validar_texto(objeto, "attention_object")

    motivo = _validar_texto(dados["reason"], "reason")
    direcao = dados["direction"]
    if not isinstance(direcao, str) or direcao not in DIRECOES:
        raise RespostaVLMInvalida(
            "O campo 'direction' deve ser uma destas direções: " + ", ".join(DIRECOES)
        )
    if objeto is None and direcao != "CENTER":
        raise RespostaVLMInvalida(
            "Quando 'attention_object' for null, 'direction' deve ser CENTER"
        )

    return {
        "attention_object": objeto,
        "reason": motivo,
        "direction": direcao,
    }