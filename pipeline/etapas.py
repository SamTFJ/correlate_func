"""
Etapas do Requisito 2: reconstrução dos sons cardíacos a partir da Figure1.png.

Cada função corresponde a um bloco do pipeline e é reutilizada pelos notebooks:

    1. Segmentação da ROI ........ detectar_paineis, recortar_roi
    2. Remoção de elementos ...... remover_grade, isolar_curva
    3. Redução de ruído .......... mapa_de_azul (Gaussiano do correlation.py)
    4. Extração e amostragem ..... extrair_curva, reamostrar_sinal
    5. Exportação ................ salvar_wav

Toda filtragem espacial (Gaussiano e Sobel) usa a correlação implementada do
zero em correlation.py. O scipy.ndimage só é usado para rotular componentes
conexos e dilatar máscaras binárias (operações morfológicas, não filtragem).
"""
import wave
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from scipy import ndimage

from correlation import Correlator

ROOT = Path(__file__).resolve().parent.parent
FIGURA = ROOT / 'images' / 'Figure1.png'
OUTPUT = Path(__file__).resolve().parent / 'output'

FS = 5000  # frequência de amostragem do áudio (Hz)

# Rótulos de tempo iniciais (em s) e passo entre marcas de cada gráfico na Figure 1
SINAIS = {
    'normal': {'t0': 5.665, 'passo': 0.050},
    'still':  {'t0': 1.345, 'passo': 0.050},
    'vsd':    {'t0': 1.085, 'passo': 0.050},
}


# --------------------------------------------------------------------------
# Utilidades
# --------------------------------------------------------------------------

def carregar_figura(caminho=FIGURA):
    """Lê a figura como RGB em float64 no intervalo [0, 1] (descarta o alfa)."""
    return plt.imread(caminho)[:, :, :3].astype(np.float64)


def normalizar(img):
    """Escala a imagem pelo seu máximo e limita a [0, 1] para salvar/exibir."""
    return np.clip(img / img.max(), 0, 1)


def pasta_de_saida(nome):
    """Cria (se preciso) e devolve pipeline/output/<nome>."""
    pasta = OUTPUT / nome
    pasta.mkdir(parents=True, exist_ok=True)
    return pasta


# --------------------------------------------------------------------------
# 1. Segmentação da ROI
# --------------------------------------------------------------------------

def centros_de_linhas(perfil, limiar, gap=3):
    """
    Encontra os centros das linhas contínuas em um perfil 1D.

    perfil: fração de pixels de borda em cada linha (ou coluna) da imagem.
    Posições acima do limiar viram "ativas"; posições ativas separadas por
    até `gap` pixels pertencem à mesma linha, cujo centro é a média das pontas.
    """
    ativo = perfil > limiar
    ativo[:2] = ativo[-2:] = False  # ignora as bordas falsas do zero-padding
    idx = np.flatnonzero(ativo)
    if idx.size == 0:
        return []

    quebras = np.flatnonzero(np.diff(idx) > gap)
    inicios = np.r_[idx[0], idx[quebras + 1]]
    fins = np.r_[idx[quebras], idx[-1]]
    return ((inicios + fins) / 2).tolist()


def sequencias_regulares(centros, min_esp, max_esp, min_linhas, max_faltas=2, tol=2.0):
    """
    Agrupa linhas igualmente espaçadas (uma grade) e ajusta suas posições por reta.

    Percorre os centros em ordem. Cada novo centro entra no grupo atual se a
    distância até o último for 1, 2, ... (max_faltas + 1) vezes o espaçamento
    do grupo (permite linhas faltando). Grupos com pelo menos `min_linhas`
    linhas viram grades, com posições regularizadas por mínimos quadrados.
    """
    def passos_entre(dist, esp_ref):
        """Quantos espaçamentos cabem em `dist` (0 se nenhum valor é coerente)."""
        for k in range(1, max_faltas + 2):
            esp = dist / k
            dentro_da_faixa = min_esp <= esp <= max_esp
            coerente = esp_ref is None or abs(esp - esp_ref) <= tol
            if dentro_da_faixa and coerente:
                return k
        return 0

    grupos = []
    posicoes, indices = [centros[0]], [0]  # posição de cada linha e seu índice na grade
    for c in centros[1:]:
        dist = c - posicoes[-1]
        esp_ref = (posicoes[-1] - posicoes[0]) / indices[-1] if len(posicoes) > 1 else None

        # Linha espúria entre duas linhas da grade: ignora
        if len(posicoes) >= 3 and dist < esp_ref - tol:
            continue

        k = passos_entre(dist, esp_ref)
        if k:
            posicoes.append(c)
            indices.append(indices[-1] + k)
            continue

        # Quebra de sequência: fecha o grupo e começa outro
        grupos.append((posicoes, indices))
        if passos_entre(dist, None) == 1:
            posicoes, indices = [posicoes[-1], c], [0, 1]
        else:
            posicoes, indices = [c], [0]
    grupos.append((posicoes, indices))

    grades = []
    for posicoes, indices in grupos:
        if len(posicoes) >= min_linhas:
            esp, inicio = np.polyfit(indices, posicoes, 1)
            grades.append(inicio + esp * np.arange(indices[-1] + 1))
    return grades


def bordas_sobel(cinza, correlator):
    """Gaussiano seguido de Sobel X e Y (correlation.py). Devolve |gx|, |gy|."""
    suave = correlator.apply(cinza, 'gauss')
    gx = np.abs(correlator.apply(suave, 'sobel_x'))
    gy = np.abs(correlator.apply(suave, 'sobel_y'))
    return gx, gy


def detectar_paineis(rgb, correlator):
    """
    Detecta os 3 gráficos (ROIs) pela grade de cada um.

    1. Sobel Y marca as linhas horizontais da grade; cada sequência regular
       de 9 linhas (8 intervalos de 25%) é um painel: topo +100%, meio 0%,
       base -100%.
    2. Dentro da faixa do painel, Sobel X marca as linhas verticais, que são
       as marcas de tempo (grid_x).
    """
    gx, gy = bordas_sobel(rgb.mean(axis=2), correlator)

    linhas_h = centros_de_linhas((gy > 0.05).mean(axis=1), limiar=0.85)
    paineis = []
    for grade_h in sequencias_regulares(linhas_h, 20, 35, min_linhas=5, max_faltas=0):
        dy = grade_h[1] - grade_h[0]          # pixels por linha da grade (25%)
        bottom = grade_h[-1]                  # linha de -100%
        zero = bottom - 4 * dy                # linha de 0%
        top = max(bottom - 8 * dy, 0)         # linha de +100%

        faixa = slice(int(top) + 3, int(bottom) - 2)
        linhas_v = centros_de_linhas((gx[faixa] > 0.05).mean(axis=0), limiar=0.90)
        grid_x = max(sequencias_regulares(linhas_v, 50, 80, min_linhas=5), key=len)
        paineis.append({'top': top, 'bottom': bottom, 'zero': zero, 'dy': dy, 'grid_x': grid_x})
    return paineis, gx, gy


def recortar_roi(rgb, painel, margem=2):
    """Recorta a área interna da grade do painel. Devolve a ROI e seu offset (linha, coluna)."""
    r0 = int(np.ceil(painel['top'])) + margem
    r1 = int(np.floor(painel['bottom'])) - margem + 1
    c0 = int(np.ceil(painel['grid_x'][0])) + margem
    c1 = int(np.floor(painel['grid_x'][-1])) - margem + 1
    return rgb[r0:r1, c0:c1], (r0, c0)


# --------------------------------------------------------------------------
# 2. Remoção de elementos gráficos  +  3. Redução de ruído
# --------------------------------------------------------------------------

def remover_grade(roi):
    """Pixels claros e sem cor (baixa saturação) são a grade: viram branco."""
    saturacao = roi.max(axis=2) - roi.min(axis=2)
    grade = (saturacao < 0.10) & (roi.mean(axis=2) > 0.55)
    sem_grade = roi.copy()
    sem_grade[grade] = 1.0
    return sem_grade


def mapa_de_azul(rgb, correlator):
    """
    "Azulidade" de cada pixel (B - max(R, G)), antes e depois do Gaussiano.

    O traçado é azul; eixos e textos pretos têm azulidade ~0. A suavização
    Gaussiana (correlation.py) remove ruído e fecha falhas finas na curva.
    """
    bruto = np.clip(rgb[:, :, 2] - np.maximum(rgb[:, :, 0], rgb[:, :, 1]), 0, 1)
    return bruto, correlator.apply(bruto, 'gauss')


def isolar_curva(mascara, largura_min=0.10):
    """
    Mantém só os componentes conexos que formam o traçado.

    Componentes que atravessam mais de `largura_min` da largura da ROI são a
    curva principal; componentes curtos são rótulos (S1, S2, VSD, SM...) e só
    ficam se encostarem na curva principal (até 2 px de distância).
    """
    rotulos, _ = ndimage.label(mascara, structure=np.ones((3, 3)))
    larguras = np.array([s[1].stop - s[1].start for s in ndimage.find_objects(rotulos)])
    principais = 1 + np.flatnonzero(larguras > largura_min * mascara.shape[1])

    vizinhanca = ndimage.binary_dilation(np.isin(rotulos, principais), iterations=2)
    encostam = np.unique(rotulos[vizinhanca & mascara])
    return np.isin(rotulos, encostam[encostam > 0])


def remover_elementos_graficos(roi, correlator):
    """
    Etapas 2 e 3 encadeadas: remove a grade, suaviza a azulidade e isola a curva.

    Devolve um dicionário com:
        sem_grade   ROI sem a grade
        limpa       ROI só com a curva (fundo branco)
        curva       azulidade suavizada apenas nos pixels da curva
        azul_bruto  azulidade antes da suavização
        n_removidos pixels azuis descartados (rótulos e anotações)
    """
    sem_grade = remover_grade(roi)
    azul_bruto, azul = mapa_de_azul(sem_grade, correlator)
    mascara = azul > 0.15
    curva_mask = isolar_curva(mascara)

    limpa = np.ones_like(sem_grade)
    limpa[curva_mask] = sem_grade[curva_mask]
    return {
        'sem_grade': sem_grade,
        'limpa': limpa,
        'curva': np.where(curva_mask, azul, 0.0),
        'azul_bruto': azul_bruto,
        'n_removidos': int((mascara & ~curva_mask).sum()),
    }


# --------------------------------------------------------------------------
# 4. Extração e amostragem
# --------------------------------------------------------------------------

def extrair_curva(curva, min_span=2):
    """
    Extrai 1 ponto (coluna, linha) por coluna, preservando picos e vales.

    Em cada coluna, o ponto padrão é o centro de massa da curva. Onde o traço
    é vertical (cobre várias linhas), usa-se a ponta de cima num pico, a ponta
    de baixo num vale e o meio nos trechos de subida/descida. As pontas são
    corrigidas por meia espessura do traço para não somar a grossura da linha.
    """
    cols, topos, bases, centros = [], [], [], []
    for j in range(curva.shape[1]):
        pesos = curva[:, j]
        linhas = np.flatnonzero(pesos > 0)
        if linhas.size == 0:
            continue
        cols.append(j)
        topos.append(linhas[0])
        bases.append(linhas[-1])
        centros.append(np.sum(linhas * pesos[linhas]) / np.sum(pesos[linhas]))

    cols = np.array(cols, dtype=float)
    ys = np.array(centros)

    meia_espessura = np.median(np.subtract(bases, topos)) / 2
    topos = np.array(topos, dtype=float) + meia_espessura
    bases = np.array(bases, dtype=float) - meia_espessura
    meios = (topos + bases) / 2

    # Vizinhos de cada coluna (nas pontas, a própria coluna)
    anterior = np.r_[meios[0], meios[:-1]]
    proximo = np.r_[meios[1:], meios[-1]]
    pico = (anterior > meios) & (proximo > meios)    # eixo y da imagem cresce para baixo
    vale = (anterior < meios) & (proximo < meios)

    vertical = bases - topos > min_span
    ys[vertical] = np.select([pico, vale], [topos, bases], default=meios)[vertical]
    return cols, ys


def reamostrar_sinal(xs, ys, offset, painel, info, fs=FS):
    """
    Converte pixels em (tempo, amplitude) e interpola na grade de `fs` Hz.

    Tempo: as marcas grid_x estão espaçadas de info['passo'] segundos a partir
    de info['t0']. Amplitude: cada linha horizontal da grade vale 25%, com 0%
    na linha `zero` (y cresce para baixo, por isso o sinal invertido).
    """
    r0, c0 = offset
    grid_x = painel['grid_x']
    n_intervalos = len(grid_x) - 1
    px_por_passo = (grid_x[-1] - grid_x[0]) / n_intervalos

    t = info['t0'] + (xs + c0 - grid_x[0]) / px_por_passo * info['passo']
    amp = (painel['zero'] - (ys + r0)) / painel['dy'] * 0.25

    duracao = n_intervalos * info['passo']
    t_out = info['t0'] + np.arange(int(round(duracao * fs))) / fs
    return t_out, np.interp(t_out, t, amp), duracao


def processar_sinal(rgb, painel, info, correlator):
    """Etapas 1 a 4 para um painel. Devolve ROI, resultado da limpeza, curva e amostras."""
    roi, offset = recortar_roi(rgb, painel)
    limpeza = remover_elementos_graficos(roi, correlator)
    xs, ys = extrair_curva(limpeza['curva'])
    t_out, amostras, duracao = reamostrar_sinal(xs, ys, offset, painel, info)
    return {'roi': roi, 'limpeza': limpeza, 'xs': xs, 'ys': ys,
            't': t_out, 'amostras': amostras, 'duracao': duracao}


# --------------------------------------------------------------------------
# 5. Exportação
# --------------------------------------------------------------------------

def para_pcm16(amostras):
    """Amplitude em [-1, 1] -> inteiros de 16 bits (little-endian)."""
    return np.round(np.clip(amostras, -1, 1) * 32767).astype('<i2')


def salvar_wav(caminho, pcm, fs=FS):
    """Grava PCM 16 bits, mono, na frequência `fs`."""
    with wave.open(str(caminho), 'wb') as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(fs)
        f.writeframes(pcm.tobytes())


def repetir_ate(pcm, segundos=10, fs=FS):
    """Repete o sinal até durar pelo menos `segundos`."""
    return np.tile(pcm, int(np.ceil(segundos * fs / len(pcm))))


def espectro_db(amostras, fs=FS):
    """Espectro de magnitude (janela de Hann), em dB relativos ao pico."""
    esp = np.abs(np.fft.rfft(amostras * np.hanning(amostras.size)))
    freqs = np.fft.rfftfreq(amostras.size, 1 / fs)
    return freqs, 20 * np.log10(esp / esp.max() + 1e-9)
