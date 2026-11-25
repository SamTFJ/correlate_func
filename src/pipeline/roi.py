import numpy as np
import matplotlib.pyplot as plt

def roi_func(image):
    # Lê a imagem
    figure = plt.imread(image)

    # Cria uma imagem limpa (Branca) com o mesmo tamanho da image1
    clean_image = np.ones_like(figure)

    mascara_azul = (figure[:, :, 2] > figure[:, :, 0] * 1.15) & \
               (figure[:, :, 2] > figure[:, :, 1] * 1.15)

    clean_image[mascara_azul] = figure[mascara_azul]

    return clean_image
