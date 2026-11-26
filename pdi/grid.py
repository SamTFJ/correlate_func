from dataclasses import dataclass

import numpy as np

from pdi.correlation import Correlator

# Eixo vertical dos gráficos: cada linha horizontal da grade vale 25%, de -100% a +100%
AMPLITUDE_STEP = 25.0
N_AMPLITUDE_STEPS = 8


@dataclass
class TimeAxis:
    """
    Eixo temporal de um gráfico: valor do primeiro rótulo (borda esquerda) e
    passo entre rótulos, transcritos dos números impressos sob o gráfico
    (ex: 5.665, 5.715, ..., 6.165). A posição em pixels de cada rótulo é
    detectada automaticamente pelas linhas da grade.
    """
    t0: float
    step: float


@dataclass
class Panel:
    """
    Um gráfico da figura, calibrado pelas linhas da grade.

    top/bottom: linhas da imagem dos eixos de +100% e -100%
    zero:       linha da imagem do 0%
    dy:         pixels por passo de 25%
    grid_x:     colunas das linhas verticais (uma por rótulo de tempo)
    """
    top: float
    bottom: float
    zero: float
    dy: float
    grid_x: np.ndarray

    @property
    def left(self):
        return self.grid_x[0]

    @property
    def right(self):
        return self.grid_x[-1]

    @property
    def n_intervals(self):
        return len(self.grid_x) - 1

    @property
    def px_per_step(self):
        return (self.right - self.left) / self.n_intervals

    def duration(self, axis):
        return self.n_intervals * axis.step

    def crop(self, image, margin=0):
        # Recorta a área interna do gráfico (dentro da moldura)
        r0 = int(np.ceil(self.top)) + margin
        r1 = int(np.floor(self.bottom)) - margin + 1
        c0 = int(np.ceil(self.left)) + margin
        c1 = int(np.floor(self.right)) - margin + 1
        return image[r0:r1, c0:c1], (r0, c0)

    def to_signal(self, xs, ys, offset, axis):
        # Converte (coluna, linha) da ROI em (tempo em s, amplitude em [-1, 1])
        r0, c0 = offset
        t = axis.t0 + (xs + c0 - self.left) / self.px_per_step * axis.step
        percent = (self.zero - (ys + r0)) / self.dy * AMPLITUDE_STEP
        return t, percent / 100.0


class GridDetector:
    """
    Localiza os gráficos da figura pelas linhas da grade, usando Gaussiano +
    Sobel calculados com a correlação do Requisito 1.

    Linhas horizontais: linhas da imagem em que quase toda a largura tem borda
    no Sobel vertical. Cada gráfico tem uma sequência de linhas igualmente
    espaçadas (+100%, +75%, ..., -100%). O gráfico (c) está cortado no topo,
    então a referência é a última linha da sequência (o eixo de -100%).

    Linhas verticais: dentro da faixa de cada gráfico, colunas com borda no
    Sobel horizontal. São 11 linhas (bordas + grade), uma por rótulo de tempo.
    """

    def __init__(self, correlator=None, edge_threshold=0.05,
                 row_fraction=0.85, col_fraction=0.90):
        self.correlator = correlator or Correlator()
        self.edge_threshold = edge_threshold  # magnitude mínima do Sobel para ser borda
        self.row_fraction = row_fraction      # fração da largura com borda para ser linha horizontal
        self.col_fraction = col_fraction      # fração da altura do gráfico com borda para ser linha vertical

    def edge_maps(self, gray):
        # Suaviza com Gaussiano e calcula os gradientes com Sobel
        smooth = self.correlator.apply(gray, 'gauss')
        gx = np.abs(self.correlator.apply(smooth, 'sobel_x'))
        gy = np.abs(self.correlator.apply(smooth, 'sobel_y'))
        return gx, gy

    def find_panels(self, gx, gy):
        row_profile = (gy > self.edge_threshold).mean(axis=1)
        rows = self._line_centers(row_profile, self.row_fraction)
        # Linhas horizontais nunca ficam escondidas: não aceita linhas faltando
        chains = self._regular_chains(rows, 20, 35, min_lines=5, max_missing=0)

        panels = []
        for chain in chains:
            dy = chain[1] - chain[0]                  # grade já ajustada: espaçamento uniforme
            bottom = chain[-1]                        # eixo de -100%
            zero = bottom - N_AMPLITUDE_STEPS / 2 * dy
            top = max(bottom - N_AMPLITUDE_STEPS * dy, 0)

            band = slice(int(top) + 3, int(bottom) - 2)
            col_profile = (gx[band] > self.edge_threshold).mean(axis=0)
            cols = self._line_centers(col_profile, self.col_fraction)
            grid_x = max(self._regular_chains(cols, 50, 80, min_lines=5), key=len)

            panels.append(Panel(top=top, bottom=bottom, zero=zero, dy=dy, grid_x=grid_x))
        return panels

    @staticmethod
    def _runs(mask):
        # Devolve os trechos [início, fim] de valores True consecutivos em um vetor
        idx = np.flatnonzero(mask)
        if idx.size == 0:
            return []
        breaks = np.flatnonzero(np.diff(idx) > 1)
        starts = np.r_[idx[0], idx[breaks + 1]]
        ends = np.r_[idx[breaks], idx[-1]]
        return list(zip(starts, ends))

    @classmethod
    def _line_centers(cls, profile, threshold, gap=3):
        # Centros das linhas encontradas em um perfil de projeção.
        # O Sobel responde dos dois lados de uma linha fina, então trechos separados
        # por até `gap` pixels são unidos. As 2 primeiras e 2 últimas posições são
        # ignoradas: ali o zero padding cria uma borda falsa (imagem branca x zeros).
        above = profile > threshold
        above[:2] = above[-2:] = False
        segments = []
        for s, e in cls._runs(above):
            if segments and s - segments[-1][1] <= gap:
                segments[-1][1] = e
            else:
                segments.append([s, e])
        return [(s + e) / 2 for s, e in segments]

    @staticmethod
    def _regular_chains(centers, min_spacing, max_spacing, min_lines, max_missing=2, tol=2.0):
        """
        Agrupa linhas consecutivas igualmente espaçadas (as linhas de uma grade).

        Uma linha da grade pode não ser detectada quando a curva passa por cima
        dela (ex: região densa do VSD). Por isso aceita saltos de até
        `max_missing` linhas faltando, desde que o espaçamento continue regular.

        Devolve, para cada grade, as posições ajustadas por mínimos quadrados
        (posição = início + índice * espaçamento), já com as linhas faltantes.
        """
        def spacing_ok(d, ref):
            # d é aceito se for 1, 2, ... vezes o espaçamento de referência
            for k in range(1, max_missing + 2):
                s = d / k
                if min_spacing <= s <= max_spacing and (ref is None or abs(s - ref) <= tol):
                    return k
            return 0

        chains = []
        current, index = [centers[0]], [0]
        for c in centers[1:]:
            ref = (current[-1] - current[0]) / index[-1] if len(current) > 1 else None
            # Com o espaçamento já confiável (3+ linhas), um candidato perto demais
            # da linha anterior é falso (ex: traço vertical da curva) e é ignorado
            if len(current) >= 3 and c - current[-1] < ref - tol:
                continue
            k = spacing_ok(c - current[-1], ref)
            if k:
                current.append(c)
                index.append(index[-1] + k)
            else:
                chains.append((current, index))
                # A nova grade pode começar na última linha da anterior
                if spacing_ok(c - current[-1], None) == 1:
                    current, index = [current[-1], c], [0, 1]
                else:
                    current, index = [c], [0]
        chains.append((current, index))

        grids = []
        for pos, idx in chains:
            if len(pos) >= min_lines:
                spacing, start = np.polyfit(idx, pos, 1)
                grids.append(start + spacing * np.arange(idx[-1] + 1))
        return grids
