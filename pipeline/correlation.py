"""
Requisito 1: correlação 2D não normalizada, implementada do zero.

A máscara desliza sobre a imagem e, em cada posição, calcula-se a soma dos
produtos ponto a ponto (produto interno de Frobenius) entre a máscara e a
região sob ela. Diferente da convolução, a máscara NÃO é invertida.
"""
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

FILTERS_PATH = Path(__file__).parent / 'filters.json'


class KernelBank:
    """Conjunto de máscaras (kernels) lidas do filters.json."""

    def __init__(self, path=FILTERS_PATH):
        with open(path) as f:
            self._filters = json.load(f)

    def names(self):
        return list(self._filters)

    def get(self, name):
        return np.array(self._filters[name], dtype=np.float64)


class Correlator:
    """
    Correlação 2D entre uma imagem e uma máscara de qualquer tamanho.

    zero_padding: True  -> preenche as bordas com zeros; saída do mesmo tamanho da entrada
                  False -> sem preenchimento; saída só onde a máscara cabe inteira
    """

    def __init__(self, zero_padding=True, kernels=None):
        self.zero_padding = zero_padding
        self.kernels = kernels or KernelBank()

    def apply(self, image, kernel):
        """
        image:  np.array (H, W) ou (H, W, C), ou caminho de um arquivo de imagem
        kernel: np.array (m, n), ou nome de uma máscara do filters.json
        """
        image = self._load_image(image)
        mask = self._load_kernel(kernel)

        # Imagem em tons de cinza ganha um eixo de canal para usar o mesmo laço
        gray = image.ndim == 2
        if gray:
            image = image[:, :, np.newaxis]

        h, w, c = image.shape
        m, n = mask.shape

        if self.zero_padding:
            image = self._pad(image, m, n)
            out_h, out_w = h, w                    # mesmo tamanho da entrada
        else:
            out_h, out_w = h - m + 1, w - n + 1    # posições onde a máscara cabe inteira
        output = np.zeros((out_h, out_w, c))

        # Laço da correlação: para cada pixel de saída, a janela m x n sob a
        # máscara é multiplicada ponto a ponto por ela e somada.
        # Todos os canais são calculados juntos, com a mesma máscara.
        weights = mask[:, :, np.newaxis]
        for i in range(out_h):
            for j in range(out_w):
                window = image[i : i + m, j : j + n, :]
                output[i, j, :] = np.sum(window * weights, axis=(0, 1))

        # Devolve no mesmo formato da entrada
        return output[:, :, 0] if gray else output

    @staticmethod
    def _load_image(image):
        """Aceita o caminho de um arquivo ou a imagem já carregada."""
        if isinstance(image, (str, Path)):
            image = plt.imread(image)
        return np.asarray(image, dtype=np.float64)

    def _load_kernel(self, kernel):
        """Aceita o nome de uma máscara do filters.json ou uma máscara qualquer."""
        if isinstance(kernel, str):
            return self.kernels.get(kernel)
        mask = np.asarray(kernel, dtype=np.float64)
        if mask.ndim != 2:
            raise ValueError('A máscara deve ser bidimensional')
        return mask

    @staticmethod
    def _pad(image, m, n):
        """
        Cerca a imagem de zeros para que a máscara m x n caiba centrada em
        todos os pixels. Máscara ímpar (3x3 -> 1, 5x5 -> 2): igual nos dois
        lados. Máscara par: o pixel que sobra vai para baixo/direita.
        """
        top, left = (m - 1) // 2, (n - 1) // 2
        bottom, right = m - 1 - top, n - 1 - left

        h, w, c = image.shape
        padded = np.zeros((h + top + bottom, w + left + right, c), dtype=image.dtype)
        padded[top : top + h, left : left + w, :] = image
        return padded


def correlate_func(image, kernel, zero_ext=True):
    """Atalho funcional: Correlator(zero_padding=zero_ext).apply(image, kernel)."""
    return Correlator(zero_padding=zero_ext).apply(image, kernel)
