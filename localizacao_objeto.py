"""Localização textual com Grounding DINO, sem API remota ou localização pelo Qwen."""

import math
import re

import torch
from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor


DINO_MODEL_ID = "IDEA-Research/grounding-dino-tiny"
BOX_THRESHOLD = 0.35
TEXT_THRESHOLD = 0.25
COMPLEMENTO_DE_LUGAR = re.compile(
    r"\s+(?:on|in|at|near|by|under|behind|beside|along|across|over|next to|in front of)\s+",
)


def validar_threshold(valor):
    if isinstance(valor, bool) or not isinstance(valor, (int, float)) or not 0 <= valor <= 1:
        raise ValueError("O limiar deve ser um número finito entre 0 e 1")
    return float(valor)


def carregar_detector(model_id=DINO_MODEL_ID, device="cuda", local_files_only=False):
    if device not in ("cuda", "cpu"):
        raise ValueError("O dispositivo do DINO deve ser cuda ou cpu")
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA indisponível para o DINO; use --dino-device cpu")

    processor = AutoProcessor.from_pretrained(model_id, local_files_only=local_files_only)
    # Evita compilação de extensões CUDA/C++ no Windows; usa operações PyTorch.
    model = AutoModelForZeroShotObjectDetection.from_pretrained(
        model_id,
        dtype=torch.float32,
        disable_custom_kernels=True,
        local_files_only=local_files_only,
    ).to(device)
    model.eval()
    return model, processor


def construir_consulta(objeto):
    if not isinstance(objeto, str) or not objeto.strip() or objeto.strip().lower() == "null":
        raise ValueError("O DINO exige uma descrição visual não vazia do objeto")
    # Uma única expressão nominal. O ponto delimita a consulta textual do detector.
    consulta = objeto.strip().lower().rstrip(". ")
    # O complemento de lugar ("on sidewalk") faz o DINO devolver o próprio lugar quando o objeto não está na imagem.
    consulta = COMPLEMENTO_DE_LUGAR.split(consulta, maxsplit=1)[0].strip() or consulta
    if not consulta:
        raise ValueError("A descrição visual não pode conter somente pontuação")
    return consulta + "."


def _validar_tamanho(tamanho_imagem):
    largura, altura = tamanho_imagem
    if any(isinstance(v, bool) or not isinstance(v, (int, float)) or v <= 0 or not math.isfinite(v)
           for v in (largura, altura)):
        raise ValueError("As dimensões da imagem devem ser positivas e finitas")
    return largura, altura


def selecionar_bbox(boxes, scores, tamanho_imagem, threshold=BOX_THRESHOLD):
    """Retorna melhor candidata e lista auditável; caixas estão em pixels xyxy."""
    largura, altura = _validar_tamanho(tamanho_imagem)
    threshold = validar_threshold(threshold)
    if len(boxes) != len(scores):
        raise ValueError("O número de caixas deve corresponder ao número de scores")

    candidatos = []
    for box, score in zip(boxes, scores):
        try:
            if len(box) != 4:
                continue
            xmin, ymin, xmax, ymax = (float(v) for v in box)
            confianca = float(score)
        except (TypeError, ValueError, OverflowError):
            continue
        if not all(math.isfinite(v) for v in (xmin, ymin, xmax, ymax, confianca)):
            continue
        if not threshold < confianca <= 1 or xmin >= xmax or ymin >= ymax:
            continue
        xmin, xmax = max(0.0, xmin), min(float(largura), xmax)
        ymin, ymax = max(0.0, ymin), min(float(altura), ymax)
        if xmin >= xmax or ymin >= ymax:
            continue
        candidatos.append({"bbox": [xmin, ymin, xmax, ymax], "score": confianca})

    # max mantém a primeira candidata em empates, sem depender de direção regional.
    selecionada = max(candidatos, key=lambda candidato: candidato["score"], default=None)
    return selecionada, candidatos


def calcular_posicao(bbox, tamanho_imagem):
    """Centro normalizado no viewport Unity: origem inferior esquerda, y para cima."""
    largura, altura = _validar_tamanho(tamanho_imagem)
    xmin, ymin, xmax, ymax = (float(v) for v in bbox)
    if not all(math.isfinite(v) for v in (xmin, ymin, xmax, ymax)):
        raise ValueError("A bounding box deve conter coordenadas finitas")
    if not (0 <= xmin < xmax <= largura and 0 <= ymin < ymax <= altura):
        raise ValueError("A bounding box deve ser válida e estar dentro da imagem original")
    return {
        "x": (xmin + xmax) / (2 * largura),
        "y": 1 - (ymin + ymax) / (2 * altura),
    }


def localizar_objeto(
    model,
    processor,
    imagem,
    objeto,
    box_threshold=BOX_THRESHOLD,
    text_threshold=TEXT_THRESHOLD,
):
    box_threshold = validar_threshold(box_threshold)
    text_threshold = validar_threshold(text_threshold)
    consulta = construir_consulta(objeto)
    inputs = processor(images=imagem, text=consulta, return_tensors="pt").to(model.device)
    with torch.inference_mode():
        outputs = model(**inputs)

    # Assinatura verificada em Transformers 5.16.1. Não usar tamanho preprocessado.
    resultado = processor.post_process_grounded_object_detection(
        outputs,
        inputs.input_ids,
        threshold=box_threshold,
        text_threshold=text_threshold,
        target_sizes=[(imagem.height, imagem.width)],
    )[0]
    selecionada, candidatos = selecionar_bbox(
        resultado["boxes"].detach().cpu().tolist(),
        resultado["scores"].detach().cpu().tolist(),
        imagem.size,
        threshold=box_threshold,
    )
    return {
        "consulta": consulta,
        "candidatos": candidatos,
        "bbox": selecionada["bbox"] if selecionada else None,
        "score": selecionada["score"] if selecionada else None,
        "position": calcular_posicao(selecionada["bbox"], imagem.size) if selecionada else None,
    }