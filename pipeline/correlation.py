"""
Requisito 1: correlação 2D não normalizada, implementada do zero.

A máscara desliza sobre a imagem e, em cada posição, calcula-se a soma dos
produtos ponto a ponto entre a máscara e a região sob ela.
Diferente da convolução, a máscara NÃO é invertida.
"""
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

FILTERS_PATH = Path(__file__).parent / 'filters.json'


class Correlation:
    """
    Correlação 2D não normalizada entre uma imagem e uma máscara.

    zero_padding=True  → bordas preenchidas com zeros; saída com mesmo tamanho da entrada.
    zero_padding=False → sem preenchimento; saída apenas onde a máscara cabe inteira.
    """

    def __init__(self, zero_padding=True):
        self.zero_padding = zero_padding

    def load(self, source):
        """
        Carrega uma imagem ou kernel e devolve um np.ndarray 2D float64.

        source: np.ndarray           → convertido para float64
                str/Path com extensão → lido como imagem (convertida para cinza)
                str sem extensão      → nome de kernel buscado em filters.json
        """
        if isinstance(source, np.ndarray):
            return np.asarray(source, dtype=np.float64)

        path = Path(source)
        if path.suffix:
            img = np.asarray(plt.imread(path), dtype=np.float64)
            return img.mean(axis=2) if img.ndim == 3 else img

        with open(FILTERS_PATH) as f:
            return np.array(json.load(f)[str(source)], dtype=np.float64)

    def _zero_extend(self, image, m, n):
        """
        Cria uma matriz maior preenchida com zeros e copia a imagem no interior.

        Para máscaras de tamanho ímpar o preenchimento é simétrico; para par,
        o pixel extra vai para baixo/direita.
        """
        top,    left   = (m - 1) // 2, (n - 1) // 2
        bottom, right  =  m - 1 - top,  n - 1 - left
        h, w = image.shape
        padded = np.zeros((h + top + bottom, w + left + right), dtype=np.float64)
        padded[top:top + h, left:left + w] = image
        return padded

    def apply(self, image, kernel):
        """
        Aplica a correlação 2D entre image e kernel.

        Ambos os argumentos são passados por load(), aceitando array,
        caminho de arquivo ou nome de kernel do filters.json.
        """
        img  = self.load(image)
        mask = self.load(kernel)

        if img.ndim != 2 or mask.ndim != 2:
            raise ValueError('Imagem e máscara devem ser bidimensionais (2D)')

        h, w = img.shape
        m, n = mask.shape

        if self.zero_padding:
            img = self._zero_extend(img, m, n)
            out_h, out_w = h, w
        else:
            out_h, out_w = h - m + 1, w - n + 1

        output = np.zeros((out_h, out_w))
        for i in range(out_h):
            for j in range(out_w):
                output[i, j] = np.sum(img[i:i + m, j:j + n] * mask)

        return output
