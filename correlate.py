import numpy as np
import matplotlib.pyplot as plt
import json
from pathlib import Path

# Caminho do json com os filtros, relativo a este arquivo
# (assim funciona independente do diretório de onde o script é chamado)
FILTERS_PATH = Path(__file__).parent / 'filters.json'


def load_filter(name):
    # Lê o filtro do arquivo json e transforma em np.array
    with open(FILTERS_PATH, 'r') as f:
        filters = json.load(f)
    return np.array(filters[name], dtype=np.float64)


def correlate_func(input, kernel, zero_ext=True):
    """
    Correlação 2D não normalizada entre a imagem `input` e a máscara `kernel`.

    input:    np.array (H, W) ou (H, W, C), ou caminho de um arquivo de imagem
    kernel:   np.array (m, n) de qualquer tamanho, ou nome de um filtro do filters.json
    zero_ext: True  -> preenchimento com zeros, saída com o mesmo tamanho da entrada
              False -> sem preenchimento, saída só onde a máscara cabe inteira
    """
    # Aceita tanto o caminho da imagem quanto a imagem já carregada
    if isinstance(input, (str, Path)):
        image = plt.imread(input)
    else:
        image = input
    image = np.asarray(image, dtype=np.float64)

    # Aceita tanto o nome de um filtro do json quanto uma máscara qualquer
    if isinstance(kernel, str):
        filter = load_filter(kernel)
    else:
        filter = np.asarray(kernel, dtype=np.float64)

    if filter.ndim != 2:
        raise ValueError('A máscara deve ser bidimensional')

    # Verifica a quantidade de canais de cor
    # Imagem em tons de cinza ganha um eixo de canal para usar o mesmo laço
    gray = image.ndim == 2
    if gray:
        image = image[:, :, np.newaxis]

    x1, y1, z1 = image.shape
    x2, y2 = filter.shape

    if zero_ext is True:
        # Quantidade de zeros em cada borda depende do tamanho da máscara
        # Para máscara ímpar (ex: 3x3 -> 1, 5x5 -> 2) é igual nos dois lados
        # Para máscara par sobra um pixel, que vai para baixo/direita
        top, left = (x2 - 1) // 2, (y2 - 1) // 2
        bottom, right = x2 - 1 - top, y2 - 1 - left

        # Acrescenta zeros nas linhas (x) e colunas (y), mas não no canal (z)
        image = np.pad(image, pad_width=((top, bottom), (left, right), (0, 0)),
                       mode='constant', constant_values=0)

        # Cria a matriz de saída com o mesmo tamanho da imagem original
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
