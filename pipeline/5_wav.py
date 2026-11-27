"""
Etapa 5 — Exportação WAV.

Lê as curvas processadas da etapa 3 e os metadados da etapa 1,
extrai e reamostra os sinais (mesma lógica da etapa 4), e grava
arquivos WAV (5000 Hz, 16 bits PCM, mono) em output/wav/.

Gera também versões em loop com pelo menos 10 s.
"""
import sys
import json
import wave
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

PIPELINE_DIR = Path(__file__).parent
ROOT = PIPELINE_DIR.parent
sys.path.insert(0, str(PIPELINE_DIR))

ENTRADA_IMG = ROOT / 'output' / '3_noise_reduction'
ENTRADA_META = ROOT / 'output' / '1_roi' / 'paineis.json'
OUTPUT = ROOT / 'output' / 'wav'
OUTPUT.mkdir(parents=True, exist_ok=True)

SINAIS = ['normal', 'still', 'vsd']
FS = 5000

TEMPO_INICIAL = {
    'normal': {'t0': 5.665, 'passo': 0.050},
    'still':  {'t0': 1.345, 'passo': 0.050},
    'vsd':    {'t0': 1.085, 'passo': 0.050},
}


def carregar_curva(caminho):
    """Lê o PNG como intensidade da curva: fundo = 0, traçado > 0."""
    img = np.asarray(plt.imread(caminho), dtype=np.float64)
    return 1.0 - img[:, :, :3].mean(axis=2)


def extrair_curva(curva, min_span=2):
    """Extrai 1 ponto por coluna, preservando picos e vales."""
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

    anterior = np.r_[meios[0], meios[:-1]]
    proximo = np.r_[meios[1:], meios[-1]]
    pico = (anterior > meios) & (proximo > meios)
    vale = (anterior < meios) & (proximo < meios)

    vertical = bases - topos > min_span
    ys[vertical] = np.select([pico, vale], [topos, bases], default=meios)[vertical]
    return cols, ys


def reamostrar_sinal(xs, ys, meta, info, fs=FS):
    """Converte pixels em (tempo, amplitude) e interpola na grade de fs Hz."""
    r0, c0 = meta['offset']
    grid_x = np.array(meta['grid_x'])
    n_intervalos = len(grid_x) - 1
    px_por_passo = (grid_x[-1] - grid_x[0]) / n_intervalos

    t = info['t0'] + (xs + c0 - grid_x[0]) / px_por_passo * info['passo']
    amp = (meta['zero'] - (ys + r0)) / meta['dy'] * 0.25

    duracao = n_intervalos * info['passo']
    t_out = info['t0'] + np.arange(int(round(duracao * fs))) / fs
    return t_out, np.interp(t_out, t, amp), duracao


def para_pcm16(amostras):
    """Amplitude em [-1, 1] → inteiros de 16 bits."""
    return np.round(np.clip(amostras, -1, 1) * 32767).astype('<i2')


def salvar_wav(caminho, pcm, fs=FS):
    """Grava PCM 16 bits, mono."""
    with wave.open(str(caminho), 'wb') as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(fs)
        f.writeframes(pcm.tobytes())


def repetir_ate(pcm, segundos=10, fs=FS):
    """Repete o sinal até durar pelo menos `segundos`."""
    return np.tile(pcm, int(np.ceil(segundos * fs / len(pcm))))


def run():
    with open(ENTRADA_META) as f:
        paineis = json.load(f)

    for nome in SINAIS:
        curva = carregar_curva(ENTRADA_IMG / f'{nome}_bordas.png')
        xs, ys = extrair_curva(curva)
        meta = paineis[nome]
        info = TEMPO_INICIAL[nome]
        _, amostras, _ = reamostrar_sinal(xs, ys, meta, info)

        pcm = para_pcm16(amostras)
        salvar_wav(OUTPUT / f'{nome}.wav', pcm)
        salvar_wav(OUTPUT / f'{nome}_loop.wav', repetir_ate(pcm))

        print(f'  [{nome}]  {pcm.size} amostras → {nome}.wav + {nome}_loop.wav')

    print(f'\nSalvo em {OUTPUT}')


if __name__ == '__main__':
    run()
