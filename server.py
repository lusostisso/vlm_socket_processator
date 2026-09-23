import argparse
import io
import json
import time
from datetime import datetime
from pathlib import Path

import torch
import zmq
from PIL import Image
from qwen_vl_utils import process_vision_info
from transformers import (
    AutoProcessor,
    BitsAndBytesConfig,
    Qwen2_5_VLForConditionalGeneration,
)

from analise_atencao import analisar_direcao_vlm, analisar_resposta_vlm, construir_evidencia

MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
MAX_NEW_TOKENS_DECISAO = 16
MAX_PIXELS = 1505280
PASTA_DEBUG_PADRAO = Path(__file__).resolve().parent / "debug_data"
EXTENSOES_POR_FORMATO = {
    "BMP": ".bmp",
    "GIF": ".gif",
    "JPEG": ".jpg",
    "PNG": ".png",
    "WEBP": ".webp",
}

def carregar_modelo():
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
    )
    model.eval()
    processor = AutoProcessor.from_pretrained(MODEL_ID)
    return model, processor


def construir_prompt():
    return """This single full image is a screenshot from a low-poly, voxel-style 3D video game. Do not look for photorealistic details.

Mentally divide the image from left to right into: LEFT (0-18%), SLIGHT_LEFT (18-36%), CENTER (36-64%), SLIGHT_RIGHT (64-82%), and RIGHT (82-100%).

For each region, list up to 3 short observations that could attract attention. Prioritize concrete hazards, warning signs or text, people, animals, movement, strong emotion, and unusual details over generic scenery. Inspect the sky, ground, edges, and readable signs. Look carefully for small, thin, high-contrast events; do not omit one to describe ordinary scenery. Each observation must state what is visible and its relevant condition in at most 8 words.

Describe each observation only under its matching region label. Do not copy an observation to another region. Ignore the viewer's own hands, body, backpack, or held equipment unless visibly damaged or involved in an unusual event. Use an empty list when nothing notable is visible.

Return only one compact JSON object with exactly this structure. Do not classify attention, select a direction, use Markdown, or add commentary:
{
    "scene_summary": "at most 15 words",
    "regions": {
        "LEFT": [],
        "SLIGHT_LEFT": [],
        "CENTER": [],
        "SLIGHT_RIGHT": [],
        "RIGHT": []
    }
}"""


def gerar_resposta(model, processor, messages, max_new_tokens, image_inputs=None, video_inputs=None):
    text = processor.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )

    argumentos_processor = {
        "text": [text],
        "padding": True,
        "return_tensors": "pt",
    }
    if image_inputs:
        argumentos_processor["images"] = image_inputs
    if video_inputs:
        argumentos_processor["videos"] = video_inputs

    inputs = processor(**argumentos_processor).to(model.device)
    with torch.no_grad():
        generated_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            num_beams=1,
            use_cache=True,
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

    return output_text


def processar_frame(
    model,
    processor,
    imagem_bytes,
    max_new_tokens,
):
    imagem = Image.open(io.BytesIO(imagem_bytes)).convert("RGB")

    conteudo = [
        {"type": "text", "text": construir_prompt()},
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
    image_inputs, video_inputs = process_vision_info(messages)
    return gerar_resposta(
        model,
        processor,
        messages,
        max_new_tokens,
        image_inputs=image_inputs,
        video_inputs=video_inputs,
    )


def construir_prompt_decisao(analise):
    cena = json.dumps(analise, ensure_ascii=False, separators=(",", ":"))
    return f"""Choose where a doll should turn her head based only on these five regional observations.

Priority order:
1. Immediate care: concrete danger, threat, warning, unsafe edge, collision risk, fire, lightning, or approaching motion.
2. Emotion: people, animals, social activity, fear, beauty, or another emotionally strong sight.
3. Curiosity: unusual, surprising, or novel details.

Prefer the more urgent, close, and visually prominent region within the same priority. Danger attracts the gaze; do not choose the safest walking route. The doll's own hands, body, backpack, and held equipment are not hazards by themselves. Ordinary trees, rocks, fog, darkness, mountains, buildings, paths, or clear sky are not dangers without a concrete warning or unsafe event. If the highest priority is tied or nothing merits attention, choose CENTER.

Nearby people, animals, and moving vehicles outrank static street furniture. Parking meters, hydrants, bollards, poles, and ordinary traffic signs are neutral unless they create an immediate hazard or contain an explicit warning.

Return exactly one of LEFT, SLIGHT_LEFT, CENTER, SLIGHT_RIGHT, RIGHT. Return no other text.

Regional observations:
{cena}"""


def processar_decisao(model, processor, analise):
    messages = [
        {
            "role": "user",
            "content": [
                {"type": "text", "text": construir_prompt_decisao(analise)},
            ],
        }
    ]
    resposta = gerar_resposta(
        model,
        processor,
        messages,
        MAX_NEW_TOKENS_DECISAO,
    )
    return resposta


def executar_pipeline(
    model,
    processor,
    imagem_bytes,
    max_new_tokens=512,
):
    resposta_vlm = None
    resposta_decisao_vlm = None
    analise = None
    direcao = "ERROR"
    erro = None
    t_inicio = time.perf_counter()
    try:
        resposta_vlm = processar_frame(
            model,
            processor,
            imagem_bytes,
            max_new_tokens,
        )
        analise = analisar_resposta_vlm(resposta_vlm)
        resposta_decisao_vlm = processar_decisao(model, processor, analise)
        direcao = analisar_direcao_vlm(resposta_decisao_vlm)
        analise["selected_direction"] = direcao
        analise["evidence"] = construir_evidencia(analise, direcao)
    except Exception as exc:
        erro = str(exc)

    tempo_total_ms = (time.perf_counter() - t_inicio) * 1000
    return {
        "resposta_vlm": resposta_vlm,
        "resposta_decisao_vlm": resposta_decisao_vlm,
        "analise": analise,
        "direcao": direcao,
        "tempo_processamento_ms": round(tempo_total_ms, 2),
        "erro": erro,
    }


def salvar_imagem_recebida(pasta_debug, imagem_bytes):
    identificador = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    with Image.open(io.BytesIO(imagem_bytes)) as imagem:
        extensao = EXTENSOES_POR_FORMATO.get(imagem.format, ".img")

    caminho_imagem = pasta_debug / f"{identificador}{extensao}"
    
    # Salva a imagem original recebida pela Unity
    caminho_imagem.write_bytes(imagem_bytes)
    
    return identificador, caminho_imagem


def salvar_resposta_debug(
    pasta_debug,
    identificador,
    caminho_imagem,
    resposta_vlm,
    tempo_ms,
    resposta_decisao_vlm=None,
    analise=None,
    direcao=None,
    erro=None,
):
    dados = {
        "imagem": caminho_imagem.name,
        "resposta_vlm": resposta_vlm,
        "resposta_decisao_vlm": resposta_decisao_vlm,
        "tempo_processamento_ms": round(tempo_ms, 2),
        "analise": analise,
        "direcao": direcao,
        "erro": erro,
    }
    caminho_resposta = pasta_debug / f"{identificador}_response.json"
    caminho_resposta.write_text(
        json.dumps(dados, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

def main():
    parser = argparse.ArgumentParser(
        description="Servidor ZMQ que escolhe a direção de atenção para frames da Unity"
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
    args = parser.parse_args()
    args.debug_dir.mkdir(parents=True, exist_ok=True)

    print("Carregando Qwen2.5-VL-3B em int4...")
    t0 = time.perf_counter()
    model, processor = carregar_modelo()
    print(f"Modelo carregado em {time.perf_counter() - t0:.2f}s (device: {model.device})")

    context = zmq.Context()
    socket = context.socket(zmq.REP)
    socket.bind(f"tcp://*:{args.port}")
    print(f"Servidor ZMQ escutando em tcp://*:{args.port}")
    print("Formato esperado por mensagem (multipart): [contexto_utf8?] + [imagem_bytes]")
    print(f"Dados de debug serão salvos em: {args.debug_dir.resolve()}")
    print("Aguardando frames da Unity...\n")

    while True:
        partes = socket.recv_multipart()
        imagem_bytes = partes[-1]

        identificador = None
        caminho_imagem = None
        direcao = "ERROR"
        try:
            identificador, caminho_imagem = salvar_imagem_recebida(
                args.debug_dir, imagem_bytes
            )
            resultado = executar_pipeline(
                model,
                processor,
                imagem_bytes,
                max_new_tokens=args.max_new_tokens,
            )
            direcao = resultado["direcao"]
            salvar_resposta_debug(
                args.debug_dir,
                identificador,
                caminho_imagem,
                resultado["resposta_vlm"],
                resultado["tempo_processamento_ms"],
                resposta_decisao_vlm=resultado["resposta_decisao_vlm"],
                analise=resultado["analise"],
                direcao=direcao,
                erro=resultado["erro"],
            )
            if resultado["erro"] is not None:
                print(f"Erro ao processar frame: {resultado['erro']}")
            else:
                print(
                    f"[{resultado['tempo_processamento_ms']:.0f}ms] "
                    f"{caminho_imagem.name} -> {direcao} | "
                    f"{resultado['analise']['evidence']}"
                )
        except Exception as exc:
            print(f"Erro ao processar frame: {exc}")

        socket.send_string(direcao)

if __name__ == "__main__":
    main()