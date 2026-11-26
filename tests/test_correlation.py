"""
Testa a correlação do Requisito 1 contra o SciPy e o OpenCV.

Uso:
  poetry run python -m tests.test_correlation
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import cv2
import scipy.signal

from pdi import KernelBank, correlate_func

ROOT = Path(__file__).parent.parent
IMAGES = [ROOT / "images" / "Shapes.png", ROOT / "images" / "Figure1.png"]

# Filtros do json + máscaras quaisquer (tamanhos ímpares, pares e não quadrados)
bank = KernelBank()
load_filter = bank.get
names = bank.names()
rng = np.random.default_rng(0)
random_kernels = {f'aleatoria {s[0]}x{s[1]}': rng.standard_normal(s)
                  for s in [(5, 5), (7, 7), (4, 4), (1, 3), (3, 2)]}


def reference(img, kernel, mode):
    # Correlação de referência do SciPy, aplicada canal a canal
    if img.ndim == 2:
        return scipy.signal.correlate2d(img, kernel, mode=mode, boundary='fill', fillvalue=0)
    return np.stack([reference(img[:, :, c], kernel, mode) for c in range(img.shape[2])], axis=2)


def check(label, ours, ref):
    assert ours.shape == ref.shape, f'{label}: formato {ours.shape} != {ref.shape}'
    diff = np.abs(ours - ref).max()
    assert np.allclose(ours, ref, atol=1e-6), f'{label}: diferença máxima {diff:.2e}'
    print(f'OK  {label:45s} formato={str(ours.shape):15s} dif. máx={diff:.1e}')


failures = 0
for path in IMAGES:
    rgb = plt.imread(path)[:, :, :3].astype(np.float64)
    gray = rgb.mean(axis=2)
    print(f'\n=== {path.relative_to(ROOT)} {rgb.shape}')

    tests = [(n, load_filter(n), n) for n in names]
    tests += [(n, k, k) for n, k in random_kernels.items()]

    for kname, kernel, arg in tests:
        # Testa imagem em tons de cinza e colorida, com e sem zero padding
        for img, tipo in [(gray, 'cinza'), (rgb, 'RGB')]:
            for zero_ext, mode in [(True, 'same'), (False, 'valid')]:
                label = f'{kname} | {tipo} | {mode}'
                try:
                    check(label, correlate_func(img, arg, zero_ext=zero_ext), reference(img, kernel, mode))
                except AssertionError as e:
                    failures += 1
                    print(f'ERRO {e}')

    # Comparação também com o OpenCV (filter2D calcula correlação, borda constante = 0)
    k = load_filter('gauss')
    ref_cv = cv2.filter2D(gray, -1, k, borderType=cv2.BORDER_CONSTANT)
    check('gauss | cinza | OpenCV filter2D', correlate_func(gray, 'gauss'), ref_cv)

    # Passando o caminho do arquivo diretamente
    check('mean | caminho do arquivo', correlate_func(path, 'mean'), reference(plt.imread(path), load_filter('mean'), 'same'))

print(f'\n{failures} falha(s)')

# --- Exibição lado a lado na Figure1 ---
img = plt.imread(IMAGES[1])[:, :, :3].mean(axis=2)
smooth = correlate_func(img, 'gauss')
gx = correlate_func(smooth, 'sobel_x')
gy = correlate_func(smooth, 'sobel_y')

fig, axes = plt.subplots(1, 4, figsize=(20, 6))
for ax, (title, im) in zip(axes, [("original", img),
                                  ("gauss (correlate_func)", smooth),
                                  ("gauss (scipy)", reference(img, load_filter('gauss'), 'same')),
                                  ("|Sobel| após gauss", np.hypot(gx, gy))]):
    ax.imshow(im, cmap='gray')
    ax.set_title(title)
    ax.axis('off')

plt.tight_layout()
plt.show()
