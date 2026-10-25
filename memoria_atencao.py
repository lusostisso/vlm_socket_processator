import math
import re
import time
from dataclasses import dataclass

from analise_atencao import EMOCAO_NEUTRA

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
PESO_MIN = 1
PESO_MAX = 3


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
    soma_relevancia: int
    contagem: int
    emocao: str  # última emoção dada pela VLM
    olhares: int
    area_ref: float  # fração da imagem ocupada no início do episódio de olhares
    ultimo_uso: float

    @property
    def peso(self):
        """Média das relevâncias vistas: a VLM oscila entre frames, então um 3 isolado não fixa o peso."""
        media = int(self.soma_relevancia / self.contagem + 0.5)
        return min(PESO_MAX, max(PESO_MIN, media))


class MemoriaAtencao:
    """Alvos já olhados, do mais recente ao mais antigo; esquece por tempo e por capacidade."""

    def __init__(
        self, capacidade=6, ttl=60.0, olhares_max=3, bloquear_saturados=True, fator_area=2.0,
        relogio=time.monotonic,
    ):
        if capacidade < 1:
            raise ValueError("A capacidade da memória deve ser positiva")
        if not math.isfinite(ttl) or ttl <= 0:
            raise ValueError("O TTL da memória deve ser positivo e finito")
        if olhares_max < 1:
            raise ValueError("O máximo de olhares deve ser positivo")
        if not math.isfinite(fator_area) or fator_area <= 1:
            raise ValueError("O fator de área deve ser maior que 1")
        self._capacidade = capacidade
        self._ttl = ttl
        self._olhares_max = olhares_max
        self._fator_area = fator_area
        self.bloquear_saturados = bloquear_saturados
        self._relogio = relogio
        self._entradas = []

    def olhares_permitidos(self, peso):
        """Peso 3 vale olhares_max olhares; pesos menores escalam, com mínimo de 1."""
        return max(1, round(peso * self._olhares_max / PESO_MAX))

    def descricao_orcamento(self):
        """Frase em inglês sobre o orçamento de olhares, sempre fiel ao --memoria-olhares-max configurado."""
        orcamentos = {peso: self.olhares_permitidos(peso) for peso in range(PESO_MIN, PESO_MAX + 1)}
        if len(set(orcamentos.values())) == 1:
            olhares = next(iter(orcamentos.values()))
            return (
                f"A target gets looked at {olhares} time{'s' if olhares != 1 else ''} before it counts as "
                "already explored, regardless of relevance."
            )
        menor, maior = orcamentos[PESO_MIN], orcamentos[PESO_MAX]
        return (
            f"A target's relevance is also a look budget: a {PESO_MIN} deserves {menor} look{'s' if menor != 1 else ''}, "
            f"a {PESO_MAX} deserves {maior} look{'s' if maior != 1 else ''}, before it counts as already explored."
        )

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

    def _cresceu(self, entrada, area):
        return area >= self._fator_area * entrada.area_ref

    def _limite(self, entrada):
        """Objeto neutro não se repete: um olhar só. Os demais valem os olhares do seu peso."""
        if entrada.emocao == EMOCAO_NEUTRA:
            return 1
        return self.olhares_permitidos(entrada.peso)

    def avaliar(self, descricao, area=None, emocao=None):
        """Classifica a escolha da VLM contra a memória, sem alterá-la.

        `emocao` é a da resposta atual; sem ela vale a última registrada. Objeto neutro já olhado é sempre
        bloqueado; os demais, esgotados, voltam a valer se ocupam bem mais da imagem (se aproximou).
        """
        entrada = self._buscar(_chave(descricao))
        if entrada is None:
            return "novo"
        # Ficar mais perto não muda o que é banal; só uma emoção diferente de ordinary reabre o objeto.
        if (emocao or entrada.emocao) == EMOCAO_NEUTRA:
            return "repetido_saturado"
        if entrada.olhares < self.olhares_permitidos(entrada.peso):
            return "repetido"
        if area is not None and self._cresceu(entrada, area):
            return "aproximou"
        return "repetido_saturado"

    def bloqueia(self, decisao):
        return self.bloquear_saturados and decisao == "repetido_saturado"

    def registrar(self, descricao, relevancia, emocao, area):
        self.expirar()
        nucleo, cores = _chave(descricao)
        entrada = self._buscar((nucleo, cores))
        if entrada is None:
            entrada = EntradaMemoria("", nucleo, cores, 0, 0, emocao, 0, area, 0.0)
        else:
            self._entradas.remove(entrada)
            entrada.cores = entrada.cores | cores
            if self._cresceu(entrada, area):
                entrada.olhares = 0
                entrada.area_ref = area
        entrada.descricao = " ".join(descricao.split())[:_MAX_CARACTERES_DESCRICAO]
        entrada.nucleo = nucleo
        entrada.soma_relevancia += relevancia
        entrada.contagem += 1
        entrada.emocao = emocao
        entrada.olhares += 1
        entrada.ultimo_uso = self._relogio()
        self._entradas.insert(0, entrada)
        del self._entradas[self._capacidade:]

    def resumo_prompt(self):
        """Nomes para a VLM, sem pesos nem contagens: números no prompt são copiados pelo modelo."""
        esgotados, novamente = [], []
        for entrada in self._entradas:
            saturada = entrada.olhares >= self._limite(entrada)
            (esgotados if saturada else novamente).append(entrada.descricao)
        return esgotados, novamente, self.descricao_orcamento()

    def estado(self):
        agora = self._relogio()
        return [
            {
                "objeto": e.descricao,
                "peso": e.peso,
                "emocao": e.emocao,
                "olhares": e.olhares,
                "permitidos": self._limite(e),
                "area_ref": round(e.area_ref, 4),
                "idade_s": round(agora - e.ultimo_uso, 1),
            }
            for e in self._entradas
        ]
