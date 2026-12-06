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

    def __init__(
        self, capacidade=6, ttl=60.0, repeticoes_reset=3, janela_loop=6, max_tipos_loop=2, relogio=time.monotonic,
    ):
        if capacidade < 1:
            raise ValueError("A capacidade da memória deve ser positiva")
        if not math.isfinite(ttl) or ttl <= 0:
            raise ValueError("O TTL da memória deve ser positivo e finito")
        if repeticoes_reset < 1:
            raise ValueError("As repetições para o reset devem ser positivas")
        if janela_loop < 2:
            raise ValueError("A janela de loop deve ter pelo menos 2 decisões")
        if max_tipos_loop < 1:
            raise ValueError("O máximo de tipos do loop deve ser positivo")
        self._capacidade = capacidade
        self._ttl = ttl
        self._repeticoes_reset = repeticoes_reset
        self._janela_loop = janela_loop
        self._max_tipos_loop = max_tipos_loop
        self._historico = []  # (núcleo, instante) das decisões registradas, da mais antiga à mais recente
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
        self._historico.append((nucleo, self._relogio()))
        del self._historico[:-max(self._janela_loop, self._repeticoes_reset)]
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

    def so_mesmo_tipo(self, descricao):
        """True se a memória tem entradas e todas, junto com a descrição, são o mesmo tipo de objeto
        (ligadas por palavras em comum, ex.: "chicken pecking" e "grass with chickens pecking")."""
        self.expirar()
        if not self._entradas:
            return False
        grupo = set(_chave(descricao)[0])
        restantes = [set(e.nucleo) for e in self._entradas]
        mudou = True
        while mudou:
            mudou = False
            for nucleo in list(restantes):
                if nucleo & grupo:
                    grupo |= nucleo
                    restantes.remove(nucleo)
                    mudou = True
        return not restantes

    def _recentes(self, quantidade):
        """Núcleos das últimas `quantidade` decisões ainda dentro do tempo da memória."""
        agora = self._relogio()
        validos = [n for n, t in self._historico if agora - t <= self._ttl]
        return validos[-quantidade:] if quantidade > 0 else []

    @staticmethod
    def _tipos_distintos(nucleos):
        """Conta os tipos de objeto: descrições ligadas por palavras em comum são o mesmo tipo."""
        grupos = []
        for nucleo in nucleos:
            novo = set(nucleo)
            for grupo in [g for g in grupos if g & novo]:
                grupos.remove(grupo)
                novo |= grupo
            grupos.append(novo)
        return len(grupos)

    def preso_no_mesmo_tipo(self, descricao):
        """True se as últimas `repeticoes_reset` decisões e a nova são todas do mesmo tipo de objeto."""
        recentes = self._recentes(self._repeticoes_reset)
        if len(recentes) < self._repeticoes_reset:
            return False
        return self._tipos_distintos(recentes + [_chave(descricao)[0]]) == 1

    def volta_ao_anterior(self, descricao):
        """True no padrão A, B, A: a nova decisão volta ao objeto de duas decisões atrás, depois de um outro."""
        recentes = self._recentes(2)
        if len(recentes) < 2:
            return False
        antes2, antes1 = recentes
        nova = _chave(descricao)[0]
        mesmo_tipo = lambda a, b: self._tipos_distintos([a, b]) == 1
        return mesmo_tipo(nova, antes2) and not mesmo_tipo(nova, antes1)

    def em_loop(self, descricao):
        """True no padrão A, B, A, ou se as últimas `janela_loop` decisões (com a nova) usam poucos tipos."""
        if self.volta_ao_anterior(descricao):
            return True
        recentes = self._recentes(self._janela_loop - 1)
        if len(recentes) < self._janela_loop - 1:
            return False
        return self._tipos_distintos(recentes + [_chave(descricao)[0]]) <= self._max_tipos_loop

    def limpar(self):
        self._entradas = []
        self._historico = []

    def resumo_prompt(self, com_emocao=True):
        """Decisões passadas para a VLM, sem contagens: números no prompt são copiados pelo modelo."""
        if not com_emocao:
            return [e.descricao for e in self._entradas]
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
