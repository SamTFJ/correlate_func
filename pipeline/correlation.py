import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

FILTERS_PATH = Path(__file__).parent / 'filters.json'


class KernelBank:
    """Conjunto de máscaras (kernels) lidas do filters.json."""

    def __init__(self, path=FILTERS_PATH):
        with open(path, 'r') as f:
            self._filters = json.load(f)

    def names(self):
        return list(self._filters.keys())

    def get(self, name):
        return np.array(self._filters[name], dtype=np.float64)


class Correlator:
    """
    Correlação 2D não normalizada entre uma imagem e uma máscara (Requisito 1).

    Implementada do zero, no domínio do espaço: a máscara desliza sobre a
    imagem e, em cada posição, calcula-se a soma dos produtos ponto a ponto
    (produto interno de Frobenius) entre a máscara e a região sob ela.

    zero_padding: True  -> preenchimento com zeros, saída do mesmo tamanho da entrada
                  False -> sem preenchimento, saída só onde a máscara cabe inteira
    """

    def __init__(self, zero_padding=True, kernels=None):
        self.zero_padding = zero_padding
        self.kernels = kernels or KernelBank()

    def apply(self, input, kernel):
        """
        input:  np.array (H, W) ou (H, W, C), ou caminho de um arquivo de imagem
        kernel: np.array (m, n) de qualquer tamanho, ou nome de um filtro do filters.json
        """
        image = self._load_image(input)
        filter = self._load_kernel(kernel)

        # Imagem em tons de cinza ganha um eixo de canal para usar o mesmo laço
        gray = image.ndim == 2
        if gray:
            image = image[:, :, np.newaxis]

        x1, y1, z1 = image.shape
        x2, y2 = filter.shape

        if self.zero_padding:
            image = self._pad(image, x2, y2)
            # Matriz de saída com o mesmo tamanho da imagem original
            output = np.zeros((x1, y1, z1))
        else:
            # Sem preenchimento a máscara só cabe inteira em (x1-x2+1) x (y1-y2+1) posições
            output = np.zeros((x1 - x2 + 1, y1 - y2 + 1, z1))

        # Fazendo o loop da operação de correlação: Linhas e Colunas
        # Todos os canais são calculados juntos, com a mesma máscara
        for i in range(output.shape[0]):
            for j in range(output.shape[1]):
                # Desloca a janela a cada operação de pixel
                window = image[i : i+x2, j : j+y2, :]
                # Faz a soma dos produtos ponto a ponto (produto interno de Frobenius)
                output[i, j, :] = np.sum(window * filter[:, :, np.newaxis], axis=(0, 1))

        # Devolve no mesmo formato da entrada
        if gray:
            output = output[:, :, 0]

        return output

    @staticmethod
    def _load_image(input):
        # Aceita tanto o caminho da imagem quanto a imagem já carregada
        if isinstance(input, (str, Path)):
            input = plt.imread(input)
        return np.asarray(input, dtype=np.float64)

    def _load_kernel(self, kernel):
        # Aceita tanto o nome de um filtro do json quanto uma máscara qualquer
        if isinstance(kernel, str):
            return self.kernels.get(kernel)
        filter = np.asarray(kernel, dtype=np.float64)
        if filter.ndim != 2:
            raise ValueError('A máscara deve ser bidimensional')
        return filter

    @staticmethod
    def _pad(image, x2, y2):
        # Quantidade de zeros em cada borda depende do tamanho da máscara
        # Para máscara ímpar (ex: 3x3 -> 1, 5x5 -> 2) é igual nos dois lados
        # Para máscara par sobra um pixel, que vai para baixo/direita
        top, left = (x2 - 1) // 2, (y2 - 1) // 2
        bottom, right = x2 - 1 - top, y2 - 1 - left

        # Acrescenta zeros nas linhas (x) e colunas (y), mas não no canal (z)
        return np.pad(image, pad_width=((top, bottom), (left, right), (0, 0)),
                      mode='constant', constant_values=0)


def correlate_func(input, kernel, zero_ext=True):
    # Atalho em forma de função para Correlator(zero_ext).apply(input, kernel)
    return Correlator(zero_padding=zero_ext).apply(input, kernel)
