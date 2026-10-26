import math
import re
import time
from dataclasses import dataclass

CORES = frozenset({
    "red", "orange", "yellow", "green", "blue", "purple", "violet", "pink", "brown",
    "black", "white", "gray", "grey", "gold", "golden", "silver", "beige", "cyan", "teal",
})
# Palavras que a VLM acrescenta ao nome (artigos, lugar, ação) sem mudar qual é o objeto.
_IGNORADAS = frozenset({
    "a", "an", "the", "of", "and", "on", "in", "at", "near", "by", "to", "with", "beside",
    "under", "over", "behind", "across", "next", "wearing", "crossing", "walking",
    "standing", "sitting", "running", "driving", "parked", "lying", "street", "sidewalk",
    "road", "grass", "ground", "floor", "background", "foreground",
    # Nesse contexto de desenho animado, não se sabe se é estátua/brinquedo ou o objeto real: "tiger" casa com "tiger statue".
    "statue", "sculpture", "figurine", "toy",
})
_LIMIAR_SIMILARIDADE = 0.6
_MAX_CARACTERES_DESCRICAO = 60


def _singular(palavra):
    if len(palavra) > 3 and palavra.endswith("ies"):
        return palavra[:-3] + "y"
    if len(palavra) > 4 and palavra.endswith(("ses", "xes", "ches", "shes")):
        return palavra[:-2]
    if len(palavra) > 3 and palavra.endswith("s") and not palavra.endswith(("ss", "us", "is")):
        return palavra[:-1]
    return palavra


def _chave(descricao):
    """Separa o núcleo do nome das cores: cores distintas indicam objetos distintos."""
    palavras = [_singular(p) for p in re.findall(r"[a-z]+", descricao.lower())] or [descricao.strip().lower()]
    cores = frozenset(p for p in palavras if p in CORES)
    nucleo = (
        frozenset(p for p in palavras if p not in CORES and p not in _IGNORADAS)
        or frozenset(p for p in palavras if p not in CORES)
        or frozenset(palavras)
    )
    return nucleo, cores


def _similaridade(chave_a, chave_b):
    nucleo_a, cores_a = chave_a
    nucleo_b, cores_b = chave_b
    # Sem cor em um dos lados a descrição é só menos específica; cores diferentes são outro objeto.
    if cores_a and cores_b and not cores_a & cores_b:
        return 0.0
    return len(nucleo_a & nucleo_b) / len(nucleo_a | nucleo_b)


@dataclass
class EntradaMemoria:
    descricao: str
    nucleo: frozenset
    cores: frozenset
    emocao: str  # última emoção dada pela VLM
    ultimo_uso: float


class MemoriaAtencao:
    """Decisões passadas (alvo e emoção), da mais recente à mais antiga; esquece por tempo e por capacidade."""

    def __init__(self, capacidade=6, ttl=60.0, relogio=time.monotonic):
        if capacidade < 1:
            raise ValueError("A capacidade da memória deve ser positiva")
        if not math.isfinite(ttl) or ttl <= 0:
            raise ValueError("O TTL da memória deve ser positivo e finito")
        self._capacidade = capacidade
        self._ttl = ttl
        self._relogio = relogio
        self._entradas = []

    def expirar(self):
        agora = self._relogio()
        self._entradas = [e for e in self._entradas if agora - e.ultimo_uso <= self._ttl]

    def _buscar(self, chave):
        melhor, melhor_pontuacao = None, 0.0
        for entrada in self._entradas:
            pontuacao = _similaridade(chave, (entrada.nucleo, entrada.cores))
            if pontuacao >= _LIMIAR_SIMILARIDADE and pontuacao > melhor_pontuacao:
                melhor, melhor_pontuacao = entrada, pontuacao
        return melhor

    def registrar(self, descricao, emocao):
        """O mesmo alvo (nome parecido, cores compatíveis) é atualizado em vez de duplicado."""
        self.expirar()
        nucleo, cores = _chave(descricao)
        entrada = self._buscar((nucleo, cores))
        if entrada is None:
            entrada = EntradaMemoria("", nucleo, cores, emocao, 0.0)
        else:
            self._entradas.remove(entrada)
            entrada.cores = entrada.cores | cores
        entrada.descricao = " ".join(descricao.split())[:_MAX_CARACTERES_DESCRICAO]
        entrada.nucleo = nucleo
        entrada.emocao = emocao
        entrada.ultimo_uso = self._relogio()
        self._entradas.insert(0, entrada)
        del self._entradas[self._capacidade:]

    def reconhece(self, descricao):
        """True se a descrição corresponde a um alvo já guardado na memória."""
        self.expirar()
        return self._buscar(_chave(descricao)) is not None

    def resumo_prompt(self):
        """Decisões passadas para a VLM, sem contagens: números no prompt são copiados pelo modelo."""
        return [f"{e.descricao} (emotion: {e.emocao})" for e in self._entradas]

    def estado(self):
        agora = self._relogio()
        return [
            {
                "objeto": e.descricao,
                "emocao": e.emocao,
                "idade_s": round(agora - e.ultimo_uso, 1),
            }
            for e in self._entradas
        ]
