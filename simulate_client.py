import argparse
import itertools
import os
import time

import zmq

from analise_atencao import DIRECOES

PASTA_IMAGENS = "./images"
EXTENSOES_SUPORTADAS = (".png", ".jpg", ".jpeg", ".webp")
RESPOSTAS_VALIDAS = set(DIRECOES) | {"ERROR"}


def listar_imagens(pasta):
    imagens = []
    if os.path.isdir(pasta):
        for arquivo in os.listdir(pasta):
            if arquivo.lower().endswith(EXTENSOES_SUPORTADAS):
                imagens.append(os.path.join(pasta, arquivo))
    return sorted(imagens)


def main():
    parser = argparse.ArgumentParser(
        description="Cliente que simula a Unity: envia as imagens da pasta em loop, uma a cada X segundos"
    )
    parser.add_argument("--host", type=str, default="localhost")
    parser.add_argument("--port", type=int, default=5555)
    parser.add_argument("--pasta", type=str, default=PASTA_IMAGENS)
    parser.add_argument("--intervalo", type=float, default=2.0, help="Segundos de espera entre um envio e outro")
    args = parser.parse_args()

    imagens = listar_imagens(args.pasta)
    if not imagens:
        print(f"Nenhuma imagem encontrada em: {args.pasta}")
        return

    print(f"Imagens encontradas ({len(imagens)}): {[os.path.basename(p) for p in imagens]}")
    print(f"Enviando 1 imagem a cada {args.intervalo}s para tcp://{args.host}:{args.port}. Ctrl+C para parar.\n")

    context = zmq.Context()
    socket = context.socket(zmq.REQ)
    socket.connect(f"tcp://{args.host}:{args.port}")

    contador = 0
    for caminho_imagem in itertools.cycle(imagens):
        contador += 1
        with open(caminho_imagem, "rb") as f:
            imagem_bytes = f.read()

        t0 = time.perf_counter()
        socket.send(imagem_bytes)
        direcao = socket.recv_string().strip()
        tempo = time.perf_counter() - t0

        nome = os.path.basename(caminho_imagem)
        if direcao in RESPOSTAS_VALIDAS:
            print(f"[{contador}] {nome} -> direcao='{direcao}' ({tempo * 1000:.0f}ms)")
        else:
            print(
                f"[{contador}] {nome} -> resposta inválida='{direcao}' "
                f"({tempo * 1000:.0f}ms)"
            )

        time.sleep(args.intervalo)


if __name__ == "__main__":
    main()
