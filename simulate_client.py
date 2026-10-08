import argparse
import itertools
import json
import math
import os
import time

import zmq

from analise_atencao import RespostaUnityInvalida, validar_resposta_unity

PASTA_IMAGENS = "./images"
EXTENSOES_SUPORTADAS = (".png", ".jpg", ".jpeg", ".webp")


def listar_imagens(pasta):
    imagens = []
    if os.path.isdir(pasta):
        for arquivo in os.listdir(pasta):
            if arquivo.lower().endswith(EXTENSOES_SUPORTADAS):
                imagens.append(os.path.join(pasta, arquivo))
    return sorted(imagens)


def analisar_resposta_servidor(mensagem):
    try:
        dados = json.loads(mensagem)
    except (json.JSONDecodeError, TypeError) as exc:
        raise RespostaUnityInvalida("O servidor deve retornar um JSON com position e emotion") from exc
    return validar_resposta_unity(dados)


def main():
    parser = argparse.ArgumentParser(
        description="Simula a Unity: envia imagens e recebe o centro normalizado do alvo e emoção"
    )
    parser.add_argument("--host", type=str, default="localhost")
    parser.add_argument("--port", type=int, default=5555)
    parser.add_argument("--pasta", type=str, default=PASTA_IMAGENS)
    parser.add_argument("--intervalo", type=float, default=2.0, help="Segundos de espera após cada resposta")
    args = parser.parse_args()
    if not math.isfinite(args.intervalo) or args.intervalo < 0:
        parser.error("--intervalo deve ser um número finito não negativo")
    if not 1 <= args.port <= 65535:
        parser.error("--port deve estar entre 1 e 65535")

    imagens = listar_imagens(args.pasta)
    if not imagens:
        print(f"Nenhuma imagem encontrada em: {args.pasta}")
        return

    print(f"Imagens encontradas ({len(imagens)}): {[os.path.basename(p) for p in imagens]}")
    print(f"Enviando para tcp://{args.host}:{args.port}, aguardando cada resposta + {args.intervalo}s. Ctrl+C para parar.\n")

    context = zmq.Context()
    socket = context.socket(zmq.REQ)
    try:
        socket.connect(f"tcp://{args.host}:{args.port}")
        for contador, caminho_imagem in enumerate(itertools.cycle(imagens), start=1):
            with open(caminho_imagem, "rb") as f:
                imagem_bytes = f.read()

            t0 = time.perf_counter()
            socket.send(imagem_bytes)
            mensagem = socket.recv_string()
            tempo = time.perf_counter() - t0
            nome = os.path.basename(caminho_imagem)
            try:
                resposta = analisar_resposta_servidor(mensagem)
                posicao = resposta["position"]
                print(
                    f"[{contador}] {nome} -> x={posicao['x']:.4f}, y={posicao['y']:.4f}, "
                    f"emotion={resposta['emotion']} ({tempo * 1000:.0f}ms)"
                )
            except RespostaUnityInvalida as exc:
                print(f"[{contador}] {nome} -> resposta inválida={mensagem!r}: {exc}")
            time.sleep(args.intervalo)
    except KeyboardInterrupt:
        print("\nCliente encerrado.")
    finally:
        socket.close(linger=0)
        context.term()


if __name__ == "__main__":
    main()
