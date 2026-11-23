"""
Requisito 2: reconstrução dos sinais de áudio (.wav) a partir da Figura 1 do artigo
(Normal, Still e VSD).

Etapas:
  1. Segmentação das ROIs (os três gráficos) usando Gaussiano + Sobel da correlate_func
  2. Remoção da grade, dos eixos e dos textos/rótulos
  3. Redução de ruído (Gaussiano) e limiarização da curva
  4. Mapeamento pixel -> (tempo, amplitude) e reamostragem para 5000 Hz
  5. Gravação dos arquivos .wav (PCM 16 bits, mono)

Uso:
  poetry run python pipeline.py
"""
import wave
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy import ndimage

from correlate import correlate_func

FIGURE_PATH = Path(__file__).parent / 'images' / 'Figure1.png'
OUTPUT_DIR = Path(__file__).parent / 'output'

# Parâmetros do áudio exigidos na especificação
FS = 5000          # amostras por segundo
SAMPLE_WIDTH = 2   # 16 bits por amostra
CHANNELS = 1       # mono

# Gráficos de cima para baixo na Figura 1
SIGNALS = ['normal', 'still', 'vsd']

# Eixo temporal: valor do primeiro rótulo (borda esquerda) e passo entre rótulos,
# transcritos dos números impressos sob cada gráfico (ex: 5.665, 5.715, ..., 6.165).
# A posição em pixels de cada rótulo é detectada automaticamente pelas linhas da grade.
TIME_AXIS = {
    'normal': {'t0': 5.665, 'step': 0.050},
    'still':  {'t0': 1.345, 'step': 0.050},
    'vsd':    {'t0': 1.085, 'step': 0.050},
}

# Eixo vertical: cada linha horizontal da grade vale 25%, de -100% a +100%
AMPLITUDE_STEP = 25.0
N_AMPLITUDE_STEPS = 8

# Limiares
EDGE_THRESHOLD = 0.05      # magnitude mínima do Sobel para considerar borda
LINE_FRACTION_ROWS = 0.85  # fração da largura com borda para ser linha horizontal
LINE_FRACTION_COLS = 0.90  # fração da altura do gráfico com borda para ser linha vertical
SATURATION_GRAY = 0.10     # abaixo disso o pixel é considerado cinza/preto (sem cor)
BLUE_THRESHOLD = 0.15      # "azulidade" mínima (após o Gaussiano) para ser curva


# --------------------------------------------------------------------------
# Utilitários
# --------------------------------------------------------------------------

def runs(mask):
    # Devolve os trechos [início, fim] de valores True consecutivos em um vetor
    idx = np.flatnonzero(mask)
    if idx.size == 0:
        return []
    breaks = np.flatnonzero(np.diff(idx) > 1)
    starts = np.r_[idx[0], idx[breaks + 1]]
    ends = np.r_[idx[breaks], idx[-1]]
    return list(zip(starts, ends))


def line_centers(profile, threshold, gap=3):
    # Centros das linhas encontradas em um perfil de projeção.
    # O Sobel responde dos dois lados de uma linha fina, então trechos separados
    # por até `gap` pixels são unidos. As 2 primeiras e 2 últimas posições são
    # ignoradas: ali o zero padding cria uma borda falsa (imagem branca x zeros).
    above = profile > threshold
    above[:2] = above[-2:] = False
    segments = []
    for s, e in runs(above):
        if segments and s - segments[-1][1] <= gap:
            segments[-1][1] = e
        else:
            segments.append([s, e])
    return [(s + e) / 2 for s, e in segments]


def regular_chains(centers, min_spacing, max_spacing, min_lines, max_missing=2, tol=2.0):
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


def saturation(rgb):
    # Diferença entre o maior e o menor canal: 0 para cinza/preto/branco
    return rgb.max(axis=2) - rgb.min(axis=2)


def blueness(rgb):
    # Quanto o canal azul se destaca dos outros dois
    return np.clip(rgb[:, :, 2] - np.maximum(rgb[:, :, 0], rgb[:, :, 1]), 0, 1)


# --------------------------------------------------------------------------
# 1. Segmentação das regiões de interesse
# --------------------------------------------------------------------------

def edge_maps(gray):
    # Suaviza com Gaussiano e calcula os gradientes com Sobel (Requisito 1)
    smooth = correlate_func(gray, 'gauss')
    gx = np.abs(correlate_func(smooth, 'sobel_x'))
    gy = np.abs(correlate_func(smooth, 'sobel_y'))
    return gx, gy


def find_panels(gx, gy):
    """
    Localiza os três gráficos pelas linhas da grade.

    Linhas horizontais: linhas da imagem em que quase toda a largura tem borda
    no Sobel vertical. Cada gráfico tem uma sequência de linhas igualmente
    espaçadas (+100%, +75%, ..., -100%). O gráfico (c) está cortado no topo,
    então a referência é a última linha da sequência (o eixo de -100%).

    Linhas verticais: dentro da faixa de cada gráfico, colunas com borda no
    Sobel horizontal. São 11 linhas (bordas + grade), uma por rótulo de tempo.
    """
    row_profile = (gy > EDGE_THRESHOLD).mean(axis=1)
    rows = line_centers(row_profile, LINE_FRACTION_ROWS)
    chains = regular_chains(rows, 20, 35, min_lines=5, max_missing=0)

    panels = []
    for chain in chains:
        dy = chain[1] - chain[0]                  # grade já ajustada: espaçamento uniforme
        bottom = chain[-1]                        # eixo de -100%
        zero = bottom - N_AMPLITUDE_STEPS / 2 * dy
        top = max(bottom - N_AMPLITUDE_STEPS * dy, 0)

        band = slice(int(top) + 3, int(bottom) - 2)
        col_profile = (gx[band] > EDGE_THRESHOLD).mean(axis=0)
        cols = line_centers(col_profile, LINE_FRACTION_COLS)
        grid_x = max(regular_chains(cols, 50, 80, min_lines=5), key=len)

        panels.append({
            'top': top, 'bottom': bottom, 'zero': zero, 'dy': dy,
            'grid_x': grid_x, 'left': grid_x[0], 'right': grid_x[-1],
        })
    return panels


def crop(image, panel, margin=0):
    # Recorta a área interna do gráfico (dentro da moldura)
    r0 = int(np.ceil(panel['top'])) + margin
    r1 = int(np.floor(panel['bottom'])) - margin + 1
    c0 = int(np.ceil(panel['left'])) + margin
    c1 = int(np.floor(panel['right'])) - margin + 1
    return image[r0:r1, c0:c1], (r0, c0)


# --------------------------------------------------------------------------
# 2. Remoção dos elementos gráficos
# --------------------------------------------------------------------------

def remove_grid(roi):
    # A grade é cinza claro (sem cor): pixels sem saturação e claros viram branco.
    # Textos pretos e a curva azul permanecem.
    out = roi.copy()
    gray = roi.mean(axis=2)
    grid = (saturation(roi) < SATURATION_GRAY) & (gray > 0.55)
    out[grid] = 1.0
    return out


def remove_text_and_axes(roi_no_grid):
    """
    Remove o que sobrou além da curva:
      - textos, eixos e marcas pretas/cinza escuro: não têm cor, então somem ao
        trabalhar só com o mapa de "azulidade"
      - rótulos azuis ("S1", "S2", "systole", "SM", "VSD"): componentes conexos
        azuis estreitos e separados da curva principal
    Devolve a imagem limpa, o mapa de "azulidade" restrito à curva e a máscara
    dos rótulos azuis removidos.
    """
    # Redução de ruído: Gaussiano (Requisito 1) no mapa de azul antes de limiarizar
    blue = correlate_func(blueness(roi_no_grid), 'gauss')
    mask = blue > BLUE_THRESHOLD

    # Componentes conexos (vizinhança 8) da máscara azul
    labels, n = ndimage.label(mask, structure=np.ones((3, 3)))
    slices = ndimage.find_objects(labels)
    widths = np.array([s[1].stop - s[1].start for s in slices])

    # A curva é formada pelos componentes largos (>10% da largura do gráfico).
    # Os rótulos são curtos (no máximo ~30 px); a curva pode se partir em
    # pedaços nos traços muito íngremes, mas cada pedaço continua largo
    main = np.isin(labels, 1 + np.flatnonzero(widths > 0.1 * mask.shape[1]))

    # Fragmentos pequenos da curva (traços quase verticais) ficam encostados na
    # curva principal; rótulos ficam afastados dela
    near_main = ndimage.binary_dilation(main, iterations=2)
    keep = main.copy()
    for k in range(n):
        comp = labels == k + 1
        if not main[comp].any() and (comp & near_main).any():
            keep |= comp

    text_blue = mask & ~keep
    clean = np.ones_like(roi_no_grid)
    clean[keep] = roi_no_grid[keep]
    curve = np.where(keep, blue, 0.0)
    return clean, curve, text_blue


# --------------------------------------------------------------------------
# 3/4. Extração e amostragem do sinal
# --------------------------------------------------------------------------

def extract_curve(curve):
    """
    Converte a máscara da curva em uma amostra (coluna, linha) por coluna.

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
    cols, centroids = np.array(cols), np.array(centroids)
    lows, highs = np.array(lows, dtype=float), np.array(highs, dtype=float)

    thickness = np.median(highs - lows)
    lows, highs = lows + thickness / 2, highs - thickness / 2
    mids = (lows + highs) / 2

    ys = centroids.copy()
    for i in range(len(cols)):
        if highs[i] - lows[i] <= 2:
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


def pixels_to_signal(xs, ys, panel, offset, name):
    # Converte (coluna, linha) da ROI em (tempo em s, amplitude em [-1, 1])
    r0, c0 = offset
    axis = TIME_AXIS[name]
    grid_x = panel['grid_x']
    n_intervals = len(grid_x) - 1
    px_per_step = (grid_x[-1] - grid_x[0]) / n_intervals

    x_abs = xs + c0
    t = axis['t0'] + (x_abs - grid_x[0]) / px_per_step * axis['step']

    y_abs = ys + r0
    percent = (panel['zero'] - y_abs) / panel['dy'] * AMPLITUDE_STEP
    amplitude = percent / 100.0

    duration = n_intervals * axis['step']
    return t, amplitude, axis['t0'], duration


def resample(t, amplitude, t0, duration, fs=FS):
    # Interpolação linear para uma grade de tempo uniforme com frequência fs
    t_out = t0 + np.arange(int(round(duration * fs))) / fs
    return t_out, np.interp(t_out, t, amplitude)


# --------------------------------------------------------------------------
# 5. Exportação
# --------------------------------------------------------------------------

def write_wav(path, signal, fs=FS):
    # Quantização em 16 bits PCM: 100% da escala do gráfico = fundo de escala
    pcm = np.round(np.clip(signal, -1, 1) * 32767).astype('<i2')
    with wave.open(str(path), 'wb') as f:
        f.setnchannels(CHANNELS)
        f.setsampwidth(SAMPLE_WIDTH)
        f.setframerate(fs)
        f.writeframes(pcm.tobytes())


# --------------------------------------------------------------------------
# Figuras para o relatório
# --------------------------------------------------------------------------

def save_image(path, image, cmap=None):
    plt.imsave(path, np.clip(image, 0, 1), cmap=cmap)


def plot_panels(rgb, panels, path):
    fig, ax = plt.subplots(figsize=(8, 10))
    ax.imshow(rgb)
    for name, p in zip(SIGNALS, panels):
        ax.add_patch(plt.Rectangle((p['left'], p['top']), p['right'] - p['left'],
                                   p['bottom'] - p['top'], fill=False, ec='red', lw=1.5))
        ax.axhline(p['zero'], color='orange', lw=0.8, ls='--')
        for x in p['grid_x']:
            ax.plot([x, x], [p['bottom'], p['bottom'] + 6], color='green', lw=1)
        ax.text(p['left'] + 5, p['top'] + 15, name, color='red', fontsize=12, weight='bold')
    ax.set_title('ROIs detectadas (vermelho), linha de 0% (laranja), marcas de tempo (verde)')
    ax.axis('off')
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_overlay(roi, xs, ys, path, title):
    fig, ax = plt.subplots(figsize=(10, 3.5))
    ax.imshow(roi)
    ax.plot(xs, ys, color='red', lw=0.7)
    ax.set_title(title)
    ax.axis('off')
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_comparison(results, path):
    fig, axes = plt.subplots(len(results), 2, figsize=(14, 9))
    for row, (name, (t, x)) in zip(axes, results.items()):
        row[0].plot(t, x * 100, lw=0.7)
        row[0].set_xlim(t[0], t[-1])
        row[0].set_ylim(-100, 100)
        row[0].set_ylabel('%')
        row[0].set_title(f'{name}: forma de onda (fs = {FS} Hz)')
        row[0].grid(alpha=0.3)

        spectrum = np.abs(np.fft.rfft(x * np.hanning(x.size)))
        freqs = np.fft.rfftfreq(x.size, 1 / FS)
        row[1].plot(freqs, 20 * np.log10(spectrum / spectrum.max() + 1e-9), lw=0.7)
        row[1].set_xlim(0, 800)
        row[1].set_ylim(-60, 2)
        row[1].set_ylabel('dB')
        row[1].set_title(f'{name}: espectro de magnitude')
        row[1].grid(alpha=0.3)
    axes[-1][0].set_xlabel('tempo (s)')
    axes[-1][1].set_xlabel('frequência (Hz)')
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


# --------------------------------------------------------------------------
# Pipeline completo
# --------------------------------------------------------------------------

def main():
    wav_dir = OUTPUT_DIR / 'wav'
    fig_dir = OUTPUT_DIR / 'figures'
    wav_dir.mkdir(parents=True, exist_ok=True)
    fig_dir.mkdir(parents=True, exist_ok=True)

    rgb = plt.imread(FIGURE_PATH)[:, :, :3].astype(np.float64)
    gray = rgb.mean(axis=2)

    print('1. Detectando bordas (Gaussiano + Sobel) e segmentando os gráficos...')
    gx, gy = edge_maps(gray)
    save_image(fig_dir / '00_sobel_magnitude.png', np.hypot(gx, gy) / np.hypot(gx, gy).max(), cmap='gray')
    panels = find_panels(gx, gy)
    if len(panels) != len(SIGNALS):
        raise RuntimeError(f'Esperava {len(SIGNALS)} gráficos, encontrei {len(panels)}')
    plot_panels(rgb, panels, fig_dir / '01_rois.png')

    results = {}
    for name, panel in zip(SIGNALS, panels):
        print(f'\n[{name}] ROI linhas {panel["top"]:.0f}-{panel["bottom"]:.0f}, '
              f'colunas {panel["left"]:.0f}-{panel["right"]:.0f}, '
              f'{panel["dy"]:.1f} px por 25%, '
              f'{(panel["right"] - panel["left"]) / (len(panel["grid_x"]) - 1):.1f} px por 0,05 s')

        # Margem de 2 px para deixar a moldura de fora
        roi, offset = crop(rgb, panel, margin=2)
        save_image(fig_dir / f'{name}_1_original.png', roi)

        print('  2. Removendo grade, eixos e textos...')
        no_grid = remove_grid(roi)
        save_image(fig_dir / f'{name}_2_sem_grade.png', no_grid)
        clean, curve, text_blue = remove_text_and_axes(no_grid)
        save_image(fig_dir / f'{name}_3_sem_texto_eixos.png', clean)
        save_image(fig_dir / f'{name}_4_curva_suavizada.png', 1 - curve / curve.max(), cmap='gray')
        print(f'     {int(text_blue.sum())} pixels de rótulos azuis removidos')

        print('  3/4. Extraindo e reamostrando o sinal...')
        xs, ys = extract_curve(curve)
        plot_overlay(roi, xs, ys, fig_dir / f'{name}_5_curva_extraida.png',
                     f'{name}: curva extraída (vermelho) sobre a ROI original')
        t, amp, t0, duration = pixels_to_signal(xs, ys, panel, offset, name)
        t_out, signal = resample(t, amp, t0, duration)
        print(f'     {len(xs)} pontos extraídos -> {signal.size} amostras '
              f'({t0:.3f} s a {t0 + duration:.3f} s, duração {duration:.3f} s)')

        path = wav_dir / f'{name}.wav'
        write_wav(path, signal)
        print(f'  5. Gravado {path.relative_to(Path(__file__).parent)}')
        results[name] = (t_out, signal)

    plot_comparison(results, fig_dir / '06_comparacao.png')
    print(f'\nFiguras intermediárias em {fig_dir.relative_to(Path(__file__).parent)}/')


if __name__ == '__main__':
    main()
