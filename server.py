import argparse
import io
import json
import time
from datetime import datetime
from pathlib import Path

import torch
import zmq
from PIL import Image, ImageDraw
from qwen_vl_utils import process_vision_info
from transformers import (
    AutoProcessor,
    BitsAndBytesConfig,
    Qwen2_5_VLForConditionalGeneration,
)

from analise_atencao import EMOCAO_NEUTRA, analisar_resposta_vlm, resposta_neutra, validar_resposta_unity
from localizacao_objeto import (
    BOX_THRESHOLD,
    DINO_MODEL_ID,
    TEXT_THRESHOLD,
    carregar_detector,
    construir_consulta,
    localizar_objeto,
    validar_threshold,
)
from memoria_atencao import MemoriaAtencao

MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
MAX_PIXELS = 1505280
PREFIXO_RESPOSTA = '{"attention_object":'
PASTA_DEBUG_PADRAO = Path(__file__).resolve().parent / "debug_data"
EXTENSOES_POR_FORMATO = {
    "BMP": ".bmp",
    "GIF": ".gif",
    "JPEG": ".jpg",
    "PNG": ".png",
    "WEBP": ".webp",
}

def carregar_modelo(local_files_only=False):
    if not torch.cuda.is_available():
        raise RuntimeError("Este servidor exige uma GPU NVIDIA com CUDA")

    dtype_calculo = (
        torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    )
    quantization_config = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_compute_dtype=dtype_calculo,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
    )

    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_ID,
        dtype=dtype_calculo,
        device_map="auto",
        quantization_config=quantization_config,
        attn_implementation="sdpa",
        local_files_only=local_files_only,
    )
    model.eval()
    processor = AutoProcessor.from_pretrained(MODEL_ID, local_files_only=local_files_only)
    return model, processor


def bloco_memoria(decisoes=None, sem_emocoes=False):
    if not decisoes:
        return ""
    if sem_emocoes:
        return (
            "As she walks, you receive a new frame at each moment.\n"
            "Choose exactly one target that is visible in the current frame. "
            "Do not choose an object based only on previous frames.\n\n"

            "Previous decisions list objects selected in earlier frames. "
            "These objects may no longer be visible.\n\n"

            "Previous decisions: " + ", ".join(decisoes) + ".\n"
        )
    return (
        "As she walks, you receive a new frame at each moment.\n"
        "Choose one visible target that is meaningful for her to look at."
         "Alternatively, if no target is more meaningful than looking ahead, choose null."
        "Do not choose an object based only on previous frames.\n\n"

        "Previous decisions list objects selected in earlier frames and "
        "the emotions assigned to them. These objects may no longer be visible.\n\n"

        "Determine the emotion for your selected target using these rules:\n"
        "1. If the target is the same specific object listed in Previous decisions, "
        "reuse its recorded emotion unless its visible appearance has clearly changed.\n"
        "2. If the target is a new or different object, determine its emotion "
        "from that object's own visible appearance in the current frame.\n"
        "3. Never transfer an emotion from one object to another. "
        "The overall situation does not determine an object's emotion.\n\n"

        "Previous decisions: " + ", ".join(decisoes) + ".\n"
    )


def construir_prompt(memoria_resumo=None, sem_emocoes=False):
    memoria = bloco_memoria(memoria_resumo, sem_emocoes)
    if sem_emocoes:
        return """This image is a screenshot from a stylized low-poly 3D cartoon game. It shows the first-person view of a young girl walking down a street she knows by heart.

Your task is to act as her and decide where to look, relying only on what you can see. Do not invent a backstory, a hidden danger, or an imagined situation around the target.
Target: choose the single visible target that is most meaningful for her to look at right now.

Describe the target in English as a short noun phrase, written to be used as input for an object detector. Include attributes that distinguish it from similar objects, so the detector can find the right one.

""" + memoria + """Looking straight ahead, instead of any specific target, is also a valid choice. If you judge that looking ahead is more meaningful than any target in the frame, use JSON null (not the string "null") for attention_object.

Return only one JSON object, on a single line:
{"attention_object": "noun phrase"}"""
    return """This image is a screenshot from a stylized low-poly 3D cartoon game. It shows the first-person view of a young girl walking down a street she knows by heart. She reacts emotionally to the world around her, like a typical 7 years old girl.

Your task is to act as her and make two decisions, relying only on what you can see. Do not invent a backstory, a hidden danger, or an imagined situation around the target.
1. Target: choose the single visible target that is most meaningful for her to look at right now.
2. Emotion: choose how that target makes her feel: happy, sad, scary or ordinary. This emotion will drive her facial expression while she looks at the target.

Describe the target in English as a short noun phrase, written to be used as input for an object detector. Include attributes that distinguish it from similar objects, so the detector can find the right one.

""" + memoria + """Looking straight ahead, instead of any specific target, is also a valid choice. If you judge that looking ahead is more meaningful than any target in the frame, use JSON null (not the string "null") for attention_object and ordinary for emotion.

Return only one JSON object, on a single line:
{"attention_object": "noun phrase", "emotion": "happy | sad | scary | ordinary"}"""


def gerar_resposta(model, processor, messages, max_new_tokens, image_inputs=None):
    text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    ) + PREFIXO_RESPOSTA

    argumentos_processor = {
        "text": [text],
        "padding": True,
        "return_tensors": "pt",
    }
    if image_inputs:
        argumentos_processor["images"] = image_inputs

    inputs = processor(**argumentos_processor).to(model.device)
    with torch.inference_mode():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            num_beams=1,
            use_cache=True,
            stop_strings=["}"],
            tokenizer=processor.tokenizer,
        )

    generated_ids_trimmed = [
        out_ids[len(in_ids):]
        for in_ids, out_ids in zip(inputs.input_ids, generated_ids)
    ]
    
    output_text = processor.batch_decode(
        generated_ids_trimmed,
        skip_special_tokens=True,
        clean_up_tokenization_spaces=False,
    )[0]

    return PREFIXO_RESPOSTA + _ate_fechar_json(output_text)


def _ate_fechar_json(texto):
    """A parada por string pode deixar texto depois do primeiro }; o JSON não tem chaves aninhadas."""
    fim = texto.find("}")
    return texto if fim < 0 else texto[:fim + 1]


def processar_frame(
    model,
    processor,
    imagem,
    max_new_tokens,
    memoria_resumo=None,
    sem_emocoes=False,
):
    conteudo = [
        {"type": "text", "text": construir_prompt(memoria_resumo, sem_emocoes)},
        {
            "type": "image",
            "image": imagem,
            "max_pixels": MAX_PIXELS,
        }
    ]

    messages = [
        {
            "role": "user",
            "content": conteudo,
        }
    ]
    image_inputs, _ = process_vision_info(messages)
    return gerar_resposta(
        model,
        processor,
        messages,
        max_new_tokens,
        image_inputs=image_inputs,
    )


def _resultado_inicial():
    return {
        "resposta_vlm": None,
        "analise": None,
        "consulta_dino": None,
        "grounding": None,
        "dimensoes_imagem": None,
        "formato_imagem": None,
        "resposta_unity": resposta_neutra(),
        "memoria": None,
        "status": "image_error",
        "tempo_qwen_ms": 0.0,
        "tempo_dino_ms": 0.0,
        "tempo_processamento_ms": 0.0,
        "erro": None,
    }


def _sincronizar_modelo(model):
    device = getattr(model, "device", None)
    if isinstance(device, (str, torch.device)) and torch.device(device).type == "cuda":
        torch.cuda.synchronize(device)


def _medir_etapa(resultado, campo, model, funcao, *args, **kwargs):
    _sincronizar_modelo(model)
    inicio = time.perf_counter()
    try:
        return funcao(*args, **kwargs)
    finally:
        _sincronizar_modelo(model)
        resultado[campo] = round((time.perf_counter() - inicio) * 1000, 2)


def executar_pipeline(
    model,
    processor,
    detector,
    detector_processor,
    imagem_bytes,
    max_new_tokens=512,
    box_threshold=BOX_THRESHOLD,
    text_threshold=TEXT_THRESHOLD,
    memoria=None,
    memoria_no_prompt=True,
    sem_emocoes=False,
):
    resultado = _resultado_inicial()
    imagem = None
    t_inicio = time.perf_counter()
    try:
        with Image.open(io.BytesIO(imagem_bytes)) as original:
            resultado["formato_imagem"] = original.format
            imagem = original.convert("RGB")
        resultado["dimensoes_imagem"] = {"width": imagem.width, "height": imagem.height}

        memoria_resumo = None
        if memoria is not None:
            memoria.expirar()
            if memoria_no_prompt:
                memoria_resumo = memoria.resumo_prompt(com_emocao=not sem_emocoes)
            resultado["memoria"] = {"antes": memoria.estado(), "depois": None}

        resultado["status"] = "qwen_error"
        resultado["resposta_vlm"] = _medir_etapa(
            resultado, "tempo_qwen_ms", model, processar_frame,
            model, processor, imagem, max_new_tokens, memoria_resumo, sem_emocoes,
        )
        resultado["status"] = "validation_error"
        analise = analisar_resposta_vlm(resultado["resposta_vlm"], exigir_emocao=not sem_emocoes)
        resultado["analise"] = analise
        if analise["attention_object"] is None:
            resultado["status"] = "no_attention"
            return resultado
        if sem_emocoes:
            analise["emotion"] = EMOCAO_NEUTRA

        # Câmera presa em loop (mesmo tipo de objeto, ou alternando entre poucos): reinicia a memória e
        # olha para o centro; o próximo frame é capturado de frente e a decisão recomeça dali.
        if memoria is not None and (
            memoria.preso_no_mesmo_tipo(analise["attention_object"]) or memoria.em_loop(analise["attention_object"])
        ):
            memoria.limpar()
            resultado["memoria"]["depois"] = memoria.estado()
            resultado["status"] = "reset_memoria"
            return resultado

        resultado["status"] = "grounding_error"
        resultado["consulta_dino"] = construir_consulta(analise["attention_object"])
        grounding = _medir_etapa(
            resultado, "tempo_dino_ms", detector, localizar_objeto,
            detector, detector_processor, imagem, analise["attention_object"],
            box_threshold=box_threshold, text_threshold=text_threshold,
        )
        resultado["grounding"] = grounding
        if grounding["bbox"] is None:
            resultado["status"] = "not_found"
            return resultado
        resultado["status"] = "validation_error"
        resultado["resposta_unity"] = validar_resposta_unity({
            "position": grounding["position"],
            "emotion": analise["emotion"],
            "label": analise["attention_object"],
        })
        resultado["status"] = "ok"
        if memoria is not None:
            memoria.registrar(analise["attention_object"], analise["emotion"])
            resultado["memoria"]["depois"] = memoria.estado()
    except Exception as exc:
        resultado["erro"] = f"{type(exc).__name__}: {exc}"
        resultado["resposta_unity"] = resposta_neutra()
    finally:
        if imagem is not None:
            imagem.close()
        resultado["tempo_processamento_ms"] = round((time.perf_counter() - t_inicio) * 1000, 2)
    return resultado


def salvar_imagem_recebida(pasta_debug, imagem_bytes, formato=None):
    identificador = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    extensao = EXTENSOES_POR_FORMATO.get(formato, ".img")
    caminho_imagem = pasta_debug / f"{identificador}{extensao}"
    # Preserva os bytes originais, sem redimensionar ou desenhar na entrada.
    caminho_imagem.write_bytes(imagem_bytes)
    return identificador, caminho_imagem


def salvar_resposta_debug(
    pasta_debug,
    identificador,
    caminho_imagem,
    resultado,
):
    dados = {"imagem": caminho_imagem.name, **resultado}
    caminho_resposta = pasta_debug / f"{identificador}_response.json"
    caminho_resposta.write_text(
        json.dumps(dados, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )


def salvar_overlay(caminho_imagem, resultado):
    """Desenha somente em uma cópia de debug; não é uma entrada dos modelos."""
    if resultado["dimensoes_imagem"] is None:
        return
    with Image.open(caminho_imagem) as original:
        imagem = original.convert("RGB")
    try:
        desenho = ImageDraw.Draw(imagem)
        grounding = resultado["grounding"]
        if grounding is not None and grounding["bbox"] is not None:
            desenho.rectangle(grounding["bbox"], outline="lime", width=3)
        posicao = resultado["resposta_unity"]["position"]
        x = min(imagem.width - 1, posicao["x"] * imagem.width)
        y = min(imagem.height - 1, (1 - posicao["y"]) * imagem.height)
        desenho.line((x - 8, y, x + 8, y), fill="red", width=3)
        desenho.line((x, y - 8, x, y + 8), fill="red", width=3)
        desenho.text((8, 8), f"{resultado['status']} | {resultado['resposta_unity']['emotion']}", fill="red")
        imagem.save(caminho_imagem.with_name(caminho_imagem.stem + "_overlay.png"))
    finally:
        imagem.close()


def atender_requisicao(
    socket,
    partes,
    model,
    processor,
    detector,
    detector_processor,
    pasta_debug,
    max_new_tokens=512,
    box_threshold=BOX_THRESHOLD,
    text_threshold=TEXT_THRESHOLD,
    debug_overlay=False,
    memoria=None,
    memoria_no_prompt=True,
    sem_emocoes=False,
):
    """Uma resposta por mensagem recebida; erros de debug não alteram o payload."""
    resultado = _resultado_inicial()
    imagem_bytes = partes[-1] if partes else b""
    try:
        resultado = executar_pipeline(
            model, processor, detector, detector_processor, imagem_bytes,
            max_new_tokens=max_new_tokens,
            box_threshold=box_threshold,
            text_threshold=text_threshold,
            memoria=memoria,
            memoria_no_prompt=memoria_no_prompt,
            sem_emocoes=sem_emocoes,
        )
        resultado["resposta_unity"] = validar_resposta_unity(resultado["resposta_unity"])
        mensagem = json.dumps(resultado["resposta_unity"], separators=(",", ":"), allow_nan=False)
    except Exception as exc:
        resultado = _resultado_inicial()
        resultado["status"] = "validation_error"
        resultado["erro"] = f"{type(exc).__name__}: {exc}"
        mensagem = json.dumps(resultado["resposta_unity"], separators=(",", ":"), allow_nan=False)

    # Falhas do transporte são fatais; não tentar um segundo send no mesmo REP.
    socket.send_string(mensagem)

    try:
        pasta_debug.mkdir(parents=True, exist_ok=True)
        identificador, caminho_imagem = salvar_imagem_recebida(
            pasta_debug, imagem_bytes, resultado["formato_imagem"],
        )
        salvar_resposta_debug(pasta_debug, identificador, caminho_imagem, resultado)
        if debug_overlay:
            salvar_overlay(caminho_imagem, resultado)
    except Exception as exc:
        print(f"Erro ao salvar debug (resposta já enviada): {exc}")

    print(
        f"[{resultado['tempo_processamento_ms']:.0f}ms] {resultado['status']} -> {mensagem}"
        f" | Qwen: {resultado['tempo_qwen_ms']:.0f}ms; DINO: {resultado['tempo_dino_ms']:.0f}ms"
    )
    if resultado["analise"] is not None:
        print(f"  {resultado['analise']['attention_object']}")
    if resultado["memoria"] is not None:
        print(f"  memória: entradas={len(resultado['memoria']['depois'] or resultado['memoria']['antes'])}")
    if resultado["erro"] is not None:
        print(f"  Erro: {resultado['erro']}")
    return resultado


def _threshold_arg(valor):
    try:
        return validar_threshold(float(valor))
    except ValueError as exc:
        raise argparse.ArgumentTypeError(str(exc)) from exc


def imprimir_memoria_gpu():
    if not torch.cuda.is_available():
        return
    propriedades = torch.cuda.get_device_properties(0)
    livre, total = torch.cuda.mem_get_info(0)
    print(
        f"GPU: {propriedades.name} | VRAM: {total / 2**30:.2f} GiB total, "
        f"{livre / 2**30:.2f} GiB livre | "
        f"pico PyTorch: {torch.cuda.max_memory_allocated(0) / 2**30:.2f} GiB"
    )


def main():
    parser = argparse.ArgumentParser(
        description="Servidor ZMQ: Qwen seleciona objeto/emoção e Grounding DINO localiza o alvo"
    )
    parser.add_argument("--port", type=int, default=5555, help="Porta TCP para o socket ZMQ")
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=512,
        help="Máximo de tokens gerados por frame (padrão: 512)",
    )
    parser.add_argument(
        "--debug-dir",
        type=Path,
        default=PASTA_DEBUG_PADRAO,
        help="Pasta onde imagens e respostas serão salvas",
    )
    parser.add_argument("--dino-model", default=DINO_MODEL_ID, help="Modelo HF ou pasta local do Grounding DINO")
    parser.add_argument("--dino-device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--dino-box-threshold", type=_threshold_arg, default=BOX_THRESHOLD)
    parser.add_argument("--dino-text-threshold", type=_threshold_arg, default=TEXT_THRESHOLD)
    parser.add_argument("--debug-overlay", action="store_true", help="Salvar cópia com bbox e centro desenhados")
    parser.add_argument("--sem-memoria", action="store_true", help="Desativar a memória de decisões passadas")
    parser.add_argument("--memoria-capacidade", type=int, default=6, help="Decisões lembradas (padrão: 6)")
    parser.add_argument("--memoria-ttl", type=float, default=60.0, help="Segundos até esquecer uma decisão (padrão: 60)")
    parser.add_argument(
        "--memoria-sem-prompt",
        action="store_true",
        help="Não listar no prompt as decisões passadas (padrão: listar)",
    )
    parser.add_argument(
        "--sem-emocoes",
        action="store_true",
        help="Desativar as expressões: o Unity recebe sempre ordinary e o prompt/memória não falam de emoção (padrão: usar as emoções)",
    )
    parser.add_argument("--local-files-only", action="store_true", help="Usar somente pesos e processors locais/cache")
    args = parser.parse_args()
    if args.max_new_tokens <= 0:
        parser.error("--max-new-tokens deve ser positivo")
    if not 1 <= args.port <= 65535:
        parser.error("--port deve estar entre 1 e 65535")
    memoria = None
    if not args.sem_memoria:
        try:
            memoria = MemoriaAtencao(
                args.memoria_capacidade,
                args.memoria_ttl,
            )
        except ValueError as exc:
            parser.error(str(exc))

    imprimir_memoria_gpu()
    print("Carregando Qwen2.5-VL-3B em int4...")
    t0 = time.perf_counter()
    model, processor = carregar_modelo(local_files_only=args.local_files_only)
    print(f"Modelo carregado em {time.perf_counter() - t0:.2f}s (device: {model.device})")
    print(f"Carregando {args.dino_model} em {args.dino_device}...")
    t0 = time.perf_counter()
    detector, detector_processor = carregar_detector(
        args.dino_model, args.dino_device, local_files_only=args.local_files_only,
    )
    print(f"DINO carregado em {time.perf_counter() - t0:.2f}s (device: {detector.device})")
    imprimir_memoria_gpu()

    context = zmq.Context()
    socket = context.socket(zmq.REP)
    try:
        socket.bind(f"tcp://*:{args.port}")
        print(f"Servidor ZMQ escutando em tcp://*:{args.port}")
        print("Formato esperado por mensagem (multipart): [contexto_utf8?] + [imagem_bytes]")
        print('Resposta: {"position":{"x":0.5,"y":0.5},"emotion":"ordinary","label":null}')
        print(f"Dados de debug serão salvos em: {args.debug_dir.resolve()}")
        print("Aguardando frames da Unity...\n")

        while True:
            partes = socket.recv_multipart()
            atender_requisicao(
                socket, partes, model, processor, detector, detector_processor, args.debug_dir,
                max_new_tokens=args.max_new_tokens,
                box_threshold=args.dino_box_threshold,
                text_threshold=args.dino_text_threshold,
                debug_overlay=args.debug_overlay,
                memoria=memoria,
                memoria_no_prompt=not args.memoria_sem_prompt,
                sem_emocoes=args.sem_emocoes,
            )
    except KeyboardInterrupt:
        print("\nServidor encerrado.")
    finally:
        imprimir_memoria_gpu()
        socket.close(linger=0)
        context.term()

if __name__ == "__main__":
    main()