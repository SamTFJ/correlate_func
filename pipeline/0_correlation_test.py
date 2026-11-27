"""
Requisito 1 — Teste da função de correlação.

Gera um único PNG comparando a implementação própria com scipy.signal.correlate2d
e cv2.filter2D para cada combinação de imagem × filtro.
Os valores são exibidos sem normalização; vmin/vmax são fixados pelo intervalo real
de cada linha para manter a escala consistente entre as três implementações.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import correlate2d

PIPELINE_DIR = Path(__file__).parent
ROOT = PIPELINE_DIR.parent
sys.path.insert(0, str(PIPELINE_DIR))

from correlation import Correlation

OUTPUT = ROOT / 'output' / '0_correlation_test'
OUTPUT.mkdir(parents=True, exist_ok=True)

IMAGES = {
    'shapes':  ROOT / 'images' / 'Shapes.png',
    'testpat': ROOT / 'images' / 'testpat.1k.color2.tif',
}
FILTERS = ['mean', 'gauss', 'sobel_x', 'sobel_y']
COLS = ['Original', 'Nossa impl.', 'scipy', 'cv2']


def apply_scipy(img, kernel):
    """Correlação 2D com zero-padding, mesmo tamanho da entrada."""
    return correlate2d(img, kernel, mode='same', boundary='fill', fillvalue=0)


def apply_cv2(img, kernel):
    """cv2.filter2D com borda constante zero (equivalente ao nosso zero-padding)."""
    return cv2.filter2D(
        img.astype(np.float32), ddepth=-1,
        kernel=kernel.astype(np.float32),
        borderType=cv2.BORDER_CONSTANT,
    ).astype(np.float64)


def run():
    corr = Correlation(zero_padding=True)
    images = {name: corr.load(path) for name, path in IMAGES.items()}

    for filt_name in FILTERS:
        kernel = corr.load(filt_name)
        n_rows = len(images)
        n_cols = len(COLS)

        fig, axes = plt.subplots(n_rows, n_cols, figsize=(n_cols * 4, n_rows * 3))
        if n_rows == 1:
            axes = axes[np.newaxis, :]

        for row, (img_name, img) in enumerate(images.items()):
            nossa = corr.apply(img, filt_name)
            sp    = apply_scipy(img, kernel)
            cv    = apply_cv2(img, kernel)

            vmin = min(nossa.min(), sp.min(), cv.min())
            vmax = max(nossa.max(), sp.max(), cv.max())

            for col, (ax, data, vm) in enumerate(zip(
                axes[row],
                [img,  nossa, sp,   cv],
                [(img.min(), img.max()), (vmin, vmax), (vmin, vmax), (vmin, vmax)],
            )):
                ax.imshow(data, cmap='gray', vmin=vm[0], vmax=vm[1], aspect='auto')
                ax.axis('off')
                if row == 0:
                    ax.set_title(COLS[col], fontsize=10, fontweight='bold')
                if col == 0:
                    ax.set_ylabel(img_name, fontsize=9, rotation=0, labelpad=55, va='center')
                    ax.yaxis.set_visible(True)

            print(f'[{filt_name}][{img_name}]  erro máx. vs scipy = {np.abs(nossa - sp).max():.2e}')

        fig.suptitle(f'Filtro: {filt_name}', fontsize=13, fontweight='bold')
        fig.tight_layout()
        out_path = OUTPUT / f'{filt_name}.png'
        fig.savefig(out_path, dpi=120)
        plt.close(fig)
        print(f'  → {out_path}')


if __name__ == '__main__':
    run()
