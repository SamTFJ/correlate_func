"""
Etapa 4 — Extração e Amostragem do Sinal.

Lê as curvas processadas da etapa 3 (output/3_noise_reduction/<sinal>_bordas.png)
e os metadados dos painéis da etapa 1 (output/1_roi/paineis.json).

Para cada sinal:
  1. Extrai 1 ponto por coluna (centro de massa ou ponta de pico/vale).
  2. Converte pixel → tempo (via grid_x) e pixel → amplitude (via zero e dy).
  3. Reamostra por interpolação linear numa grade de 5000 Hz.

Salva em output/4_extraction/:
  - {nome}_curva.png: curva extraída sobreposta à imagem.
  - {nome}_forma_de_onda.png: forma de onda (tempo × amplitude).
  - comparacao.png: todos os sinais lado a lado.
"""
import sys
import json
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

PIPELINE_DIR = Path(__file__).parent
ROOT = PIPELINE_DIR.parent
sys.path.insert(0, str(PIPELINE_DIR))

ENTRADA_IMG = ROOT / 'output' / '3_noise_reduction'
ENTRADA_META = ROOT / 'output' / '1_roi' / 'paineis.json'
OUTPUT = ROOT / 'output' / '4_extraction'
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
    """
    Extrai 1 ponto (coluna, linha) por coluna, preservando picos e vales.

    Centro de massa nos trechos horizontais; ponta de cima em picos,
    ponta de baixo em vales. Corrige por meia espessura do traço.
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

    anterior = np.r_[meios[0], meios[:-1]]
    proximo = np.r_[meios[1:], meios[-1]]
    pico = (anterior > meios) & (proximo > meios)
    vale = (anterior < meios) & (proximo < meios)

    vertical = bases - topos > min_span
    ys[vertical] = np.select([pico, vale], [topos, bases], default=meios)[vertical]
    return cols, ys


def reamostrar_sinal(xs, ys, meta, info, fs=FS):
    """
    Converte pixels em (tempo, amplitude) e interpola na grade de fs Hz.

    Tempo: grid_x espaçadas de info['passo'] segundos a partir de info['t0'].
    Amplitude: cada dy pixels vale 25%, com 0% na linha 'zero'.
    """
    r0, c0 = meta['offset']
    grid_x = np.array(meta['grid_x'])
    n_intervalos = len(grid_x) - 1
    px_por_passo = (grid_x[-1] - grid_x[0]) / n_intervalos

    t = info['t0'] + (xs + c0 - grid_x[0]) / px_por_passo * info['passo']
    amp = (meta['zero'] - (ys + r0)) / meta['dy'] * 0.25

    duracao = n_intervalos * info['passo']
    t_out = info['t0'] + np.arange(int(round(duracao * fs))) / fs
    return t_out, np.interp(t_out, t, amp), duracao


def run():
    with open(ENTRADA_META) as f:
        paineis = json.load(f)

    resultados = {}
    for nome in SINAIS:
        curva = carregar_curva(ENTRADA_IMG / f'{nome}_bordas.png')
        xs, ys = extrair_curva(curva)
        meta = paineis[nome]
        info = TEMPO_INICIAL[nome]
        t_out, amostras, duracao = reamostrar_sinal(xs, ys, meta, info)
        resultados[nome] = {'xs': xs, 'ys': ys, 't': t_out,
                            'amostras': amostras, 'duracao': duracao, 'curva': curva}

        fig, ax = plt.subplots(figsize=(10, 3.5))
        ax.imshow(1.0 - curva, cmap='gray', vmin=0, vmax=1)
        ax.plot(xs, ys, color='red', lw=0.7)
        ax.set_title(f'{nome}: curva extraída')
        ax.axis('off')
        fig.tight_layout()
        fig.savefig(OUTPUT / f'{nome}_curva.png', dpi=120)
        plt.close(fig)

        fig, ax = plt.subplots(figsize=(10, 3))
        ax.plot(t_out, amostras * 100, lw=0.7)
        ax.set(xlim=(t_out[0], t_out[-1]), ylim=(-100, 100),
               xlabel='tempo (s)', ylabel='%',
               title=f'{nome}: forma de onda (fs = {FS} Hz)')
        ax.grid(alpha=0.3)
        fig.tight_layout()
        fig.savefig(OUTPUT / f'{nome}_forma_de_onda.png', dpi=120)
        plt.close(fig)

        print(f'  [{nome}]  {len(xs)} px → {amostras.size} amostras '
              f'({t_out[0]:.3f} s a {t_out[0] + duracao:.3f} s)')

    # Comparação
    fig, axes = plt.subplots(len(resultados), 1, figsize=(12, 8))
    for ax, (nome, s) in zip(axes, resultados.items()):
        ax.plot(s['t'], s['amostras'] * 100, lw=0.7)
        ax.set(xlim=(s['t'][0], s['t'][-1]), ylim=(-100, 100),
               ylabel='%', title=f'{nome}')
        ax.grid(alpha=0.3)
    axes[-1].set_xlabel('tempo (s)')
    fig.suptitle(f'Formas de onda (fs = {FS} Hz)', fontweight='bold')
    fig.tight_layout()
    fig.savefig(OUTPUT / 'comparacao.png', dpi=120)
    plt.close(fig)

    print(f'\nSalvo em {OUTPUT}')


if __name__ == '__main__':
    run()
