from ..correlate import correlate_func
import matplotlib.pyplot as plt
import numpy as np
import json
import cv2
import scipy.signal

# 1. Carrega a imagem e converte para tons de cinza (canal único)
img = plt.imread("images/Shapes.png")
if img.ndim == 3:
    img = img[:, :, 0]

# 2. Carrega o mesmo filtro do JSON para usar nas funções de referência
with open('filters.json', 'r') as f:
    filters = json.load(f)
kernel = np.array(filters['mean'], dtype=np.float32)

# --- Executa as 3 funções ---

# 1. Sua implementação personalizada
output_1 = correlate_func(input="images/Shapes.png", kernel='mean', zero_ext=True, color=True)

# 2. SciPy: correlate2d com preenchimento com zeros (boundary='fill') e mesmo tamanho ('same')
output_2 = scipy.signal.correlate2d(img, kernel, mode='same', boundary='fill', fillvalue=0)

# 3. OpenCV: filter2D (em PDI, filter2D calcula correlação cruzada 2D com borderType constante=0)
output_3 = cv2.filter2D(src=img, ddepth=-1, kernel=kernel, borderType=cv2.BORDER_CONSTANT)

# --- Exibição lado a lado para comparação ---
fig, axes = plt.subplots(1, 3, figsize=(15, 5))

axes[0].imshow(output_1, cmap='gray')
axes[0].set_title("correlate_func")
axes[0].axis('off')

axes[1].imshow(output_2, cmap='gray')
axes[1].set_title("scipy.signal.correlate2d")
axes[1].axis('off')

axes[2].imshow(output_3, cmap='gray')
axes[2].set_title("cv2.filter2D (OpenCV)")
axes[2].axis('off')

plt.tight_layout()
plt.show()
