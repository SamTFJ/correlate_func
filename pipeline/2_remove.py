"""
Etapa 2 — Remoção de Elementos Gráficos.

Remove a grade do background, eixos, marcas de escala e rótulos (S1, S2, SM, VSD)
de cada ROI, isolando apenas a curva do sinal cardíaco.

Gera uma imagem comparativa (ROI original → sem grade → curva isolada)
e as ROIs limpas de cada sinal.
"""
import sys
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy import ndimage

PIPELINE_DIR = Path(__file__).parent
ROOT = PIPELINE_DIR.parent
sys.path.insert(0, str(PIPELINE_DIR))

from correlation import Correlation

ENTRADA = ROOT / 'output' / '1_roi'
OUTPUT = ROOT / 'output' / '2_remove_el'
OUTPUT.mkdir(parents=True, exist_ok=True)

SINAIS = ['normal', 'still', 'vsd']


def remover_grade(roi):
    """Pixels claros e sem cor (baixa saturação, alto brilho) são a grade: viram branco."""
    saturacao = roi.max(axis=2) - roi.min(axis=2)
    grade = (saturacao < 0.10) & (roi.mean(axis=2) > 0.55)
    sem_grade = roi.copy()
    sem_grade[grade] = 1.0
    return sem_grade


def mapa_de_azul(rgb, corr):
    """
    Azulidade de cada pixel: B − max(R, G), suavizada com Gaussiano.

    O traçado é azul; eixos e textos pretos têm azulidade ≈ 0.
    A suavização remove ruído e fecha falhas finas na curva.
    """
    bruto = np.clip(rgb[:, :, 2] - np.maximum(rgb[:, :, 0], rgb[:, :, 1]), 0, 1)
    return bruto, corr.apply(bruto, 'gauss')


def isolar_curva(mascara, largura_min=0.10):
    """
    Mantém só os componentes conexos que formam o traçado.

    Componentes que atravessam mais de largura_min da largura da ROI são a curva
    principal. Componentes menores (rótulos S1, S2, VSD, SM) ficam apenas se
    encostarem na curva principal (até 2 px de distância).
    """
    rotulos, _ = ndimage.label(mascara, structure=np.ones((3, 3)))
    larguras = np.array([s[1].stop - s[1].start for s in ndimage.find_objects(rotulos)])
    principais = 1 + np.flatnonzero(larguras > largura_min * mascara.shape[1])

    vizinhanca = ndimage.binary_dilation(np.isin(rotulos, principais), iterations=2)
    encostam = np.unique(rotulos[vizinhanca & mascara])
    return np.isin(rotulos, encostam[encostam > 0])


def remover_elementos_graficos(roi, corr):
    """
    Remove grade, eixos e rótulos de uma ROI, isolando apenas a curva.

    Devolve um dicionário com as imagens intermediárias e o resultado final.
    """
    sem_grade = remover_grade(roi)
    azul_bruto, azul = mapa_de_azul(sem_grade, corr)
    mascara = azul > 0.12
    curva_mask = isolar_curva(mascara)

    limpa = np.ones_like(sem_grade)
    limpa[curva_mask] = sem_grade[curva_mask]
    return {
        'sem_grade': sem_grade,
        'limpa': limpa,
        'n_removidos': int((mascara & ~curva_mask).sum()),
    }


def salvar_etapas(rois_originais, resultados):
    """
    Mostra as 3 etapas de remoção lado a lado para cada sinal:
    ROI original → sem grade → curva isolada.
    """
    n = len(SINAIS)
    fig, axes = plt.subplots(n, 3, figsize=(16, 3 * n))

    for linha, nome in enumerate(SINAIS):
        roi = rois_originais[nome]
        r = resultados[nome]

        for col, (img, titulo) in enumerate(zip(
            [roi, r['sem_grade'], r['limpa']],
            [f'{nome}: ROI original', f'{nome}: sem grade', f'{nome}: curva isolada'],
        )):
            axes[linha, col].imshow(np.clip(img, 0, 1))
            axes[linha, col].set_title(titulo, fontsize=9)
            axes[linha, col].axis('off')

    fig.suptitle('remover_elementos_graficos: grade → azulidade → curva isolada',
                 fontweight='bold')
    fig.tight_layout()
    fig.savefig(OUTPUT / '1_etapas_remocao.png', dpi=120)
    plt.close(fig)


def carregar_roi(caminho):
    """Lê a ROI salva pela etapa 1 como RGB float64 em [0, 1] (descarta o alfa)."""
    return np.asarray(plt.imread(caminho), dtype=np.float64)[:, :, :3]


def run():
    corr = Correlation(zero_padding=True)

    rois_originais = {}
    resultados = {}
    for nome in SINAIS:
        roi = carregar_roi(ENTRADA / f'{nome}.png')
        rois_originais[nome] = roi

        r = remover_elementos_graficos(roi, corr)
        resultados[nome] = r

        plt.imsave(OUTPUT / f'{nome}_limpa.png', np.clip(r['limpa'], 0, 1))
        print(f'  [{nome}]  {r["n_removidos"]} pixels de rótulos removidos')

    salvar_etapas(rois_originais, resultados)

    print(f'\nSalvo em {OUTPUT}')


if __name__ == '__main__':
    run()
