import json
import math
import re


EMOCOES = ("JOY", "SADNESS", "FEAR", "ANGER", "SURPRISE", "DISGUST", "CURIOSITY", "NEUTRAL")
_BLOCO_JSON = re.compile(r"\A```(?:json)?\s*(.*?)\s*```\Z", re.IGNORECASE | re.DOTALL)


class RespostaVLMInvalida(ValueError):
    pass


class RespostaUnityInvalida(ValueError):
    pass


def resposta_neutra():
    """Cria um payload independente para evitar reutilizar o alvo de outro frame."""
    return {"position": {"x": 0.5, "y": 0.5}, "emotion": "NEUTRAL"}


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

    if set(dados) != {"attention_object", "reason", "emotion"}:
        raise RespostaVLMInvalida(
            "A resposta deve conter exatamente: attention_object, reason, emotion"
        )

    objeto = dados["attention_object"]
    if objeto is not None:
        objeto = _validar_texto(objeto, "attention_object")
        if objeto.lower() == "null":
            raise RespostaVLMInvalida("Use JSON null, não o texto 'null', para ausência de objeto")

    motivo = _validar_texto(dados["reason"], "reason")
    emocao = dados["emotion"]
    if not isinstance(emocao, str) or emocao not in EMOCOES:
        raise RespostaVLMInvalida(
            "O campo 'emotion' deve ser uma destas emoções: " + ", ".join(EMOCOES)
        )
    if objeto is None and emocao != "NEUTRAL":
        raise RespostaVLMInvalida(
            "Quando 'attention_object' for null, 'emotion' deve ser NEUTRAL"
        )

    return {
        "attention_object": objeto,
        "reason": motivo,
        "emotion": emocao,
    }


def validar_resposta_unity(dados):
    """Valida o contrato de rede, incluindo números finitos e sem booleanos."""
    if not isinstance(dados, dict) or set(dados) != {"position", "emotion"}:
        raise RespostaUnityInvalida("A resposta deve conter exatamente: position, emotion")
    posicao = dados["position"]
    if not isinstance(posicao, dict) or set(posicao) != {"x", "y"}:
        raise RespostaUnityInvalida("O campo 'position' deve conter exatamente: x, y")

    coordenadas = {}
    for eixo in ("x", "y"):
        valor = posicao[eixo]
        if isinstance(valor, bool) or not isinstance(valor, (int, float)) or not 0 <= valor <= 1:
            raise RespostaUnityInvalida(f"A coordenada '{eixo}' deve ser um número entre 0 e 1")
        if not math.isfinite(valor):
            raise RespostaUnityInvalida(f"A coordenada '{eixo}' deve ser finita")
        coordenadas[eixo] = float(valor)

    emocao = dados["emotion"]
    if not isinstance(emocao, str) or emocao not in EMOCOES:
        raise RespostaUnityInvalida("O campo 'emotion' deve ser uma destas emoções: " + ", ".join(EMOCOES))
    return {"position": coordenadas, "emotion": emocao}