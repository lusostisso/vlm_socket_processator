import json
import math
import re


EMOCOES = ("happy", "sad", "scary", "interesting", "ordinary")
EMOCAO_NEUTRA = "ordinary"
_SINONIMOS_EMOCAO = {
    "scared": "scary", "afraid": "scary", "frightened": "scary", "fear": "scary",
    "joy": "happy", "joyful": "happy", "glad": "happy", "fun": "happy", "cheerful": "happy", "pleasant": "happy",
    "sorrow": "sad", "unhappy": "sad", "upset": "sad",
    "curious": "interesting",
    "neutral": "ordinary", "normal": "ordinary", "boring": "ordinary",
}
_BLOCO_JSON = re.compile(r"\A```(?:json)?\s*(.*?)\s*```\Z", re.IGNORECASE | re.DOTALL)


class RespostaVLMInvalida(ValueError):
    pass


class RespostaUnityInvalida(ValueError):
    pass


def resposta_neutra():
    """Cria um payload independente para evitar reutilizar o alvo de outro frame."""
    return {"position": {"x": 0.5, "y": 0.5}, "emotion": EMOCAO_NEUTRA}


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


def _normalizar_emocao(valor):
    """Ignora maiúsculas/espaços e sinônimos próximos; rótulo fora dos cinco é inválido."""
    if not isinstance(valor, str):
        return valor
    rotulo = valor.strip().lower()
    return _SINONIMOS_EMOCAO.get(rotulo, rotulo)


def _normalizar_relevancia(valor):
    """Devolve (relevância 1-3, usou_padrão); ausente ou ilegível vira 1, o menor orçamento de olhares."""
    if isinstance(valor, str):
        try:
            valor = float(valor.strip())
        except ValueError:
            return 1, True
    if isinstance(valor, bool) or not isinstance(valor, (int, float)) or not math.isfinite(valor):
        return 1, True
    return min(3, max(1, round(valor))), False


def analisar_resposta_vlm(resposta_vlm):
    try:
        dados = json.loads(_conteudo_json(resposta_vlm))
    except json.JSONDecodeError as exc:
        raise RespostaVLMInvalida(f"A resposta da VLM não é um JSON válido: {exc.msg}") from exc

    if not isinstance(dados, dict):
        raise RespostaVLMInvalida("A resposta da VLM deve ser um objeto JSON")

    obrigatorios = {"attention_object", "emotion"}
    if not obrigatorios <= set(dados) <= obrigatorios | {"relevance", "reason"}:
        raise RespostaVLMInvalida(
            "A resposta deve conter attention_object, emotion e, opcionalmente, relevance e reason"
        )

    objeto = dados["attention_object"]
    if objeto is not None:
        objeto = _validar_texto(objeto, "attention_object")
        if objeto.lower() == "null":
            raise RespostaVLMInvalida("Use JSON null, não o texto 'null', para ausência de objeto")

    relevancia, relevancia_padrao = _normalizar_relevancia(dados.get("relevance"))
    emocao = _normalizar_emocao(dados["emotion"])
    if not isinstance(emocao, str) or emocao not in EMOCOES:
        raise RespostaVLMInvalida(
            "O campo 'emotion' deve ser uma destas emoções: " + ", ".join(EMOCOES)
        )
    if objeto is None and emocao != EMOCAO_NEUTRA:
        raise RespostaVLMInvalida(
            f"Quando 'attention_object' for null, 'emotion' deve ser {EMOCAO_NEUTRA}"
        )

    analise = {
        "attention_object": objeto,
        "relevance": relevancia,
        "emotion": emocao,
    }
    if relevancia_padrao:
        analise["relevance_padrao"] = True
    return analise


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