# VLM Socket Processator

Python server of the system *Reactive Gaze and Emotional Expression Guided by Vision-Language Models*. It receives frames from a Unity character over ZeroMQ, asks a Vision-Language Model what the character should look at and how it should feel, locates the target in the frame, and replies with a 2D position and an emotion.

The method, implementation details and results are described in the article:

> **Paper:** [Reactive Gaze and Emotional Expression Guided by Vision-Language Models](https://drive.google.com/file/d/1oYzovd3pintJOc7yyOrQftZV3Fzd8N3r/view?usp=sharing)

The Unity project that consumes this server is in a separate repository: [Reactive-Gaze-and-Emotional-Expression-Guided-by-Vision-Language-Models](https://github.com/lusostisso/Reactive-Gaze-and-Emotional-Expression-Guided-by-Vision-Language-Models).

Author: Luana Rauber Sostisso, VHLab, PUCRS (Escola Politécnica).

## Models

| Role | Model |
|---|---|
| Target and emotion | [`Qwen/Qwen2.5-VL-3B-Instruct`](https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct), 4-bit (NF4) |
| Target localization | [`IDEA-Research/grounding-dino-tiny`](https://huggingface.co/IDEA-Research/grounding-dino-tiny) |

Both run locally; no image leaves the machine. Weights are downloaded from Hugging Face on first use.

## Requirements

- An NVIDIA GPU with CUDA (the Qwen model requires it). Developed on an RTX PRO 1000 Blackwell Laptop GPU with 8 GiB of VRAM.
- Versions used in development: Python 3.14.7, PyTorch 2.11 (CUDA 12.8), Transformers 5.16.1, bitsandbytes 0.50.2, accelerate 1.14.0, qwen-vl-utils 0.0.14, pyzmq 27.2.0.

```
python -m venv .venv
.venv\Scripts\python.exe -m pip install torch torchvision accelerate transformers pillow qwen-vl-utils bitsandbytes pyzmq
```

Install a PyTorch build that supports your GPU/CUDA version.

## Running

```
.venv\Scripts\python.exe server.py
```

Wait for `Servidor ZMQ escutando em tcp://*:5555` and then press Play in the Unity project. Stop with Ctrl+C.

### Options

| Option | Default | Description |
|---|---|---|
| `--port` | `5555` | TCP port of the ZeroMQ socket |
| `--max-new-tokens` | `512` | Maximum generated tokens per frame |
| `--dino-model` | `IDEA-Research/grounding-dino-tiny` | Hugging Face model or local folder |
| `--dino-device` | `cuda` | `cuda` or `cpu` |
| `--dino-box-threshold` | `0.35` | Minimum detector score |
| `--dino-text-threshold` | `0.25` | Text threshold of the detector |
| `--sem-emocoes` | off | Disable expressions: always replies `ordinary` and removes emotions from the prompt |
| `--sem-memoria` | off | Disable the history of previous decisions |
| `--memoria-capacidade` | `6` | Number of previous decisions kept |
| `--memoria-ttl` | `60` | Seconds until a decision is forgotten |
| `--memoria-sem-prompt` | off | Keep the history but do not send it to the VLM |
| `--debug-dir` | `./debug_data` | Where received frames and responses are saved |
| `--debug-overlay` | off | Also save a copy of each frame with the detected box |
| `--local-files-only` | off | Use only cached weights, no downloads |

## Protocol

ZeroMQ `REP` socket. Request: one multipart message `[text?, JPEG bytes]` (only the last part is used as the image). Response: one UTF-8 JSON frame:

```json
{"position": {"x": 0.72, "y": 0.41}, "emotion": "happy", "label": "house on hillside"}
```

- `position`: normalised box centre, origin at the **bottom-left** corner of the image.
- `emotion`: `happy`, `sad`, `scary`, `interesting` or `ordinary`.
- With no target, no detection or an error, the reply is `{"position": {"x": 0.5, "y": 0.5}, "emotion": "ordinary", "label": null}`.

## Repository contents

| Path | Content |
|---|---|
| `server.py` | ZeroMQ server, prompt and pipeline (Qwen, then Grounding DINO) |
| `localizacao_objeto.py` | Grounding DINO loading, query construction and box selection |
| `memoria_atencao.py` | History of previous decisions and loop detection |
| `analise_atencao.py` | Validation of the VLM output and of the response sent to Unity |
| `images/` | Sample frames |
| `debug_data/` | Example frames and per-request responses (VLM answer, DINO query, box, timings, status) saved by the server |
