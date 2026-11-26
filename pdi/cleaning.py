from dataclasses import dataclass

import numpy as np
from scipy import ndimage

from pdi.correlation import Correlator


@dataclass
class CleanResult:
    clean: np.ndarray       # ROI só com a curva (fundo branco)
    curve: np.ndarray       # "azulidade" suavizada, zerada fora da curva
    text_mask: np.ndarray   # pixels dos rótulos azuis removidos


class GraphicsRemover:
    """
    Remove os elementos gráficos de um gráfico recortado (ROI):
      - grade: cinza claro, sem cor
      - textos, eixos e marcas pretas/cinza escuro: não têm cor, então somem ao
        trabalhar só com o mapa de "azulidade"
      - rótulos azuis ("S1", "S2", "systole", "SM", "VSD"): componentes conexos
        azuis estreitos e separados da curva principal
    """

    def __init__(self, correlator=None, saturation_gray=0.10, grid_min_gray=0.55,
                 blue_threshold=0.15, min_curve_width=0.10):
        self.correlator = correlator or Correlator()
        self.saturation_gray = saturation_gray  # abaixo disso o pixel é cinza/preto (sem cor)
        self.grid_min_gray = grid_min_gray      # pixels sem cor mais claros que isso são grade
        self.blue_threshold = blue_threshold    # "azulidade" mínima (após o Gaussiano) para ser curva
        self.min_curve_width = min_curve_width  # largura mínima (fração da ROI) de um pedaço da curva

    @staticmethod
    def saturation(rgb):
        # Diferença entre o maior e o menor canal: 0 para cinza/preto/branco
        return rgb.max(axis=2) - rgb.min(axis=2)

    @staticmethod
    def blueness(rgb):
        # Quanto o canal azul se destaca dos outros dois
        return np.clip(rgb[:, :, 2] - np.maximum(rgb[:, :, 0], rgb[:, :, 1]), 0, 1)

    def remove_grid(self, roi):
        # Pixels sem saturação e claros viram branco. Textos pretos e a curva azul permanecem.
        out = roi.copy()
        grid = (self.saturation(roi) < self.saturation_gray) & (roi.mean(axis=2) > self.grid_min_gray)
        out[grid] = 1.0
        return out

    def remove_text_and_axes(self, roi_no_grid):
        # Redução de ruído: Gaussiano (Requisito 1) no mapa de azul antes de limiarizar
        blue = self.correlator.apply(self.blueness(roi_no_grid), 'gauss')
        mask = blue > self.blue_threshold

        keep = self._curve_components(mask)

        clean = np.ones_like(roi_no_grid)
        clean[keep] = roi_no_grid[keep]
        curve = np.where(keep, blue, 0.0)
        return CleanResult(clean=clean, curve=curve, text_mask=mask & ~keep)

    def _curve_components(self, mask):
        # Componentes conexos (vizinhança 8) da máscara azul
        labels, n = ndimage.label(mask, structure=np.ones((3, 3)))
        slices = ndimage.find_objects(labels)
        widths = np.array([s[1].stop - s[1].start for s in slices])

        # A curva é formada pelos componentes largos (>10% da largura do gráfico).
        # Os rótulos são curtos (no máximo ~30 px); a curva pode se partir em
        # pedaços nos traços muito íngremes, mas cada pedaço continua largo
        main = np.isin(labels, 1 + np.flatnonzero(widths > self.min_curve_width * mask.shape[1]))

        # Fragmentos pequenos da curva (traços quase verticais) ficam encostados na
        # curva principal; rótulos ficam afastados dela
        near_main = ndimage.binary_dilation(main, iterations=2)
        keep = main.copy()
        for k in range(n):
            comp = labels == k + 1
            if not main[comp].any() and (comp & near_main).any():
                keep |= comp
        return keep
