import numpy as np
import matplotlib.pyplot as plt
import json

def correlate_func(input, kernel=['mean','gauss'], zero_ext=True, color=True):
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

    if zero_ext is True:
        # Adiciona zeros nas bordas da imagem para evitar problemas com o filtro
        # Apenas um pixel por borda, já que o filtro é 3x3
        # Acrescenta zeros nas e linhas (x), colunas (y), mas não no canal (z)
        if image.ndim == 3:
            image = np.pad(image, pad_width=((1,1), (1,1), (0,0)), mode='constant', constant_values=0)
        
        else:
            image = np.pad(image, pad_width=((1,1), (1,1)), mode='constant', constant_values=0)
        
        # Cria a matriz de saída com o mesmo tamanho da matriz
        output = np.zeros((x1, y1, z1))
    
    else:
        # Cria a matriz de saída com um tamanho menor que o da matriz original
        # Considerando um filtro 3x3, ele tira 1 pixel de cada lado, baixo, cima, esquerda e direita
        output = np.zeros((x1-2, y1-2, z1))

    # Fazendo o loop da operação de convolução: Linhas, Colunas e Canais
    for i in range(output.shape[0]):
        for j in range(output.shape[1]):
            for k in range(output.shape[2]):
                # Desloca a janela a cada operação de pixel
                window = image[i : i+x2, j : j+y2, k]
                # Faz a soma dos produtos internos
                output[i,j,k] = np.sum(window * filter)

    return output



