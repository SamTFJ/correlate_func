import numpy as np
import matplotlib.pyplot as plt
import json

def correlate_func(input, kernel='mean', zero_ext=True, color=True):
    # Lê a imagem com matplotlib e transforma em numpy array 
    # para permitir operações vetoriais e não ter
    # problema com armazenamento de conjugados complexos
    image = plt.imread(input)

    # Lendo arquivo json com os filtros
    with open('filters.json', 'r') as f:
        filters = json.load(f)

    # transforma o json em np.array
    filter = np.array(filters[kernel])

    # Verifica a quantidade de canais de cor
    # Garante que não quebre para uma imagem RGB ou preto e branco
    if color is True:
        if image.ndim == 3:
            # Recebe o tamanho da imagem e do filtro
            x1, y1, z1 = image.shape
    
    else:
        x1, y1 = image.shape[:2]
        z1 = 1

    x2, y2 = filter.shape[:2]

    # Quantos pixels o filtro passa do centro (3x3 -> 1, 5x5 -> 2)
    a = x2 // 2
    b = y2 // 2

    if zero_ext is True:
        # Adiciona zeros nas bordas: cria uma imagem maior, toda de zeros,
        # e copia a original para o meio
        if image.ndim == 3:
            # Acrescenta zeros nas linhas (x) e colunas (y), mas não no canal (z)
            P = np.zeros((x1 + 2*a, y1 + 2*b, image.shape[2]))
            P[a:a+x1, b:b+y1, :] = image
        else:
            P = np.zeros((x1 + 2*a, y1 + 2*b))
            P[a:a+x1, b:b+y1] = image
        image = P
        # Cria a matriz de saída com o mesmo tamanho da matriz
        output = np.zeros((x1, y1, z1))
    else:
        # Cria a matriz de saída menor que a original
        # O filtro tira 'a' pixels em cima e embaixo, e 'b' nas laterais
        output = np.zeros((x1 - 2*a, y1 - 2*b, z1))

    # Fazendo o loop da operação de correlação: Linhas, Colunas e Canais
    for i in range(output.shape[0]):
        for j in range(output.shape[1]):
            for k in range(output.shape[2]):
                # Desloca a janela a cada operação de pixel
                window = image[i : i+x2, j : j+y2, k]
                # Faz a soma dos produtos internos
                output[i,j,k] = np.sum(window * filter)

    return output