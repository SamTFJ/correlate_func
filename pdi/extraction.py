import numpy as np


class CurveExtractor:
    """
    Converte o mapa da curva em uma amostra (coluna, linha) por coluna.

    Em cada coluna a curva ocupa um trecho vertical [linha_min, linha_max].
    O traço tem alguns pixels de espessura (a mediana dos trechos, já que a
    maior parte das colunas é quase horizontal), que é descontada para que os
    extremos sejam o centro do traço e não a sua borda.

      - trecho curto: a curva passa quase horizontal -> centro de massa
      - trecho longo com os vizinhos em lados opostos: a curva sobe/desce
        atravessando a coluna -> ponto médio do trecho
      - trecho longo com os dois vizinhos do mesmo lado: há um pico/vale
        dentro da coluna -> o extremo oposto aos vizinhos (preserva o pico)
    """

    def __init__(self, min_span=2):
        self.min_span = min_span  # trecho (já sem a espessura) até onde a curva é "horizontal"

    def extract(self, curve):
        cols, lows, highs, centroids = self._column_extents(curve)

        thickness = np.median(highs - lows)
        lows, highs = lows + thickness / 2, highs - thickness / 2
        mids = (lows + highs) / 2

        ys = centroids.copy()
        for i in range(len(cols)):
            if highs[i] - lows[i] <= self.min_span:
                continue
            prev_mid = mids[i - 1] if i > 0 else mids[i]
            next_mid = mids[i + 1] if i + 1 < len(cols) else mids[i]
            if prev_mid > mids[i] and next_mid > mids[i]:
                ys[i] = lows[i]      # vizinhos abaixo -> pico (linha menor = mais alto)
            elif prev_mid < mids[i] and next_mid < mids[i]:
                ys[i] = highs[i]     # vizinhos acima -> vale
            else:
                ys[i] = mids[i]      # subida ou descida contínua
        return cols.astype(float), ys

    @staticmethod
    def _column_extents(curve):
        # Para cada coluna com curva: primeira e última linha e centro de massa
        cols, lows, highs, centroids = [], [], [], []
        for j in range(curve.shape[1]):
            w = curve[:, j]
            rows = np.flatnonzero(w > 0)
            if rows.size == 0:
                continue  # coluna sem curva: será preenchida pela interpolação
            cols.append(j)
            lows.append(rows[0])
            highs.append(rows[-1])
            centroids.append(np.sum(rows * w[rows]) / np.sum(w[rows]))
        return (np.array(cols), np.array(lows, dtype=float),
                np.array(highs, dtype=float), np.array(centroids))
