"""
Etapa 3 — Redução de Ruído e Detecção de Bordas.

Lê as curvas limpas da etapa 2 (output/2_remove_el/<sinal>_limpa.png) e aplica,
sempre pela correlação de correlation.py:
  1. Gaussiano 3×3 → suavização (redução de ruído).
  2. Suavizada − k·Sobel → realce de bordas (sharpening).

Salva em output/3_noise_reduction/ a imagem suavizada e a realçada de cada sinal.
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

PIPELINE_DIR = Path(__file__).parent
ROOT = PIPELINE_DIR.parent
sys.path.insert(0, str(PIPELINE_DIR))

from correlation import Correlation

ENTRADA = ROOT / 'output' / '2_remove_el'
OUTPUT = ROOT / 'output' / '3_noise_reduction'
OUTPUT.mkdir(parents=True, exist_ok=True)

SINAIS = ['normal', 'still', 'vsd']


def carregar_curva(caminho):
    """
    Lê o PNG da etapa 2 como intensidade da curva: fundo = 0, traçado ≈ 1.

    A inversão (1 − cinza) faz o fundo coincidir com o zero-padding da
    correlação; sem ela a borda da imagem viraria uma moldura de bordas falsas.
    """
    img = np.asarray(plt.imread(caminho), dtype=np.float64)
    return 1.0 - img[:, :, :3].mean(axis=2)


def suavizar(cinza, corr):
    """Gaussiano 3×3: cada pixel vira a média ponderada da sua vizinhança 3×3."""
    return corr.apply(cinza, 'gauss')


def detectar_bordas(suave, corr):
    """Sobel X (bordas verticais) e Sobel Y (horizontais) combinados em magnitude."""
    gx = corr.apply(suave, 'sobel_x')
    gy = corr.apply(suave, 'sobel_y')
    return np.hypot(gx, gy)


def run():
    corr = Correlation(zero_padding=True)

    for nome in SINAIS:
        curva = carregar_curva(ENTRADA / f'{nome}_limpa.png')
        suave = suavizar(curva, corr)
        bordas = detectar_bordas(suave, corr)

        plt.imsave(OUTPUT / f'{nome}_suavizada.png', 1.0 - np.clip(suave, 0, 1),
                   cmap='gray', vmin=0, vmax=1)
        k = 0.1
        realce = np.clip(suave - k * bordas, 0, 1)
        plt.imsave(OUTPUT / f'{nome}_bordas.png', 1.0 - realce,
                   cmap='gray', vmin=0, vmax=1)
        print(f'  [{nome}]  {curva.shape}')

    print(f'\nSalvo em {OUTPUT}')


if __name__ == '__main__':
    run()
