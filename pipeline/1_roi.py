"""
Etapa 1 — Segmentação da Região de Interesse (ROI).

Detecta automaticamente os três gráficos (normal, still, vsd) na Figure1.png
e salva cada um como PNG separado em output/1_roi/.

Gera imagens intermediárias após cada função principal para fins didáticos.
"""
import sys
from pathlib import Path

import json

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches

PIPELINE_DIR = Path(__file__).parent
ROOT = PIPELINE_DIR.parent
sys.path.insert(0, str(PIPELINE_DIR))

from correlation import Correlation

OUTPUT = ROOT / 'output' / '1_roi'
OUTPUT.mkdir(parents=True, exist_ok=True)

FIGURA    = ROOT / 'images' / 'Figure1.png'
SINAIS    = ['normal', 'still', 'vsd']

def centros_de_linhas(perfil, limiar, gap=3):
    """
    Encontra os centros das faixas contínuas num perfil 1D.

    Posições do perfil acima de `limiar` são marcadas como ativas.
    Posições ativas separadas por até `gap` pixels pertencem à mesma faixa;
    o centro de cada faixa é a média entre seu início e seu fim.
    """
    ativo = perfil > limiar
    ativo[:2] = ativo[-2:] = False
    idx = np.flatnonzero(ativo)
    if idx.size == 0:
        return []
    quebras = np.flatnonzero(np.diff(idx) > gap)
    inicios = np.r_[idx[0], idx[quebras + 1]]
    fins    = np.r_[idx[quebras], idx[-1]]
    return ((inicios + fins) / 2).tolist()


def sequencias_regulares(centros, min_esp, max_esp, min_linhas, max_faltas=2, tol=2.0):
    """
    Agrupa centros igualmente espaçados e regulariza suas posições por mínimos quadrados.

    Percorre os centros em ordem. Um centro entra no grupo atual se a distância
    até o último for múltiplo inteiro (até max_faltas+1) do espaçamento do grupo.
    Grupos com pelo menos `min_linhas` membros são ajustados por regressão linear
    e devolvidos como grades regularizadas.
    """
    def passos_entre(dist, esp_ref):
        for k in range(1, max_faltas + 2):
            esp = dist / k
            if min_esp <= esp <= max_esp and (esp_ref is None or abs(esp - esp_ref) <= tol):
                return k
        return 0

    grupos = []
    posicoes, indices = [centros[0]], [0]
    for c in centros[1:]:
        dist    = c - posicoes[-1]
        esp_ref = (posicoes[-1] - posicoes[0]) / indices[-1] if len(posicoes) > 1 else None

        if len(posicoes) >= 3 and esp_ref and dist < esp_ref - tol:
            continue
        k = passos_entre(dist, esp_ref)
        if k:
            posicoes.append(c)
            indices.append(indices[-1] + k)
            continue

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


def detectar_paineis(rgb, corr):
    """
    Detecta os 3 painéis pela grade horizontal e vertical de cada gráfico.

    Sobel Y → linhas horizontais (topo +100 %, zero 0 %, base −100 %).
    Sobel X → marcas de tempo verticais dentro de cada painel.
    Devolve lista de painéis e as imagens de borda gx, gy para visualização.
    """
    cinza = rgb.mean(axis=2)
    suave = corr.apply(cinza, 'gauss')
    gx = np.abs(corr.apply(suave, 'sobel_x'))
    gy = np.abs(corr.apply(suave, 'sobel_y'))

    linhas_h = centros_de_linhas((gy > 0.05).mean(axis=1), limiar=0.85)
    paineis = []
    for grade_h in sequencias_regulares(linhas_h, 20, 35, min_linhas=5, max_faltas=0):
        dy     = grade_h[1] - grade_h[0]
        bottom = grade_h[-1]
        zero   = bottom - 4 * dy
        top    = max(bottom - 8 * dy, 0)

        faixa    = slice(int(top) + 3, int(bottom) - 2)
        linhas_v = centros_de_linhas((gx[faixa] > 0.05).mean(axis=0), limiar=0.90)
        grid_x   = max(sequencias_regulares(linhas_v, 50, 80, min_linhas=5), key=len)

        # extrapola a grade para cobrir toda a largura do painel, caso a detecção
        # tenha parado antes do fim (marcas mais fracas nas bordas)
        esp = grid_x[1] - grid_x[0]
        img_w = gx.shape[1]
        while grid_x[-1] + esp < img_w - 5:
            grid_x = np.append(grid_x, grid_x[-1] + esp)
        while grid_x[0] - esp > 5:
            grid_x = np.insert(grid_x, 0, grid_x[0] - esp)

        paineis.append({'top': top, 'bottom': bottom, 'zero': zero, 'dy': dy, 'grid_x': grid_x})
    return paineis, gx, gy


def recortar_roi(rgb, painel, margem=2):
    """
    Recorta a área interna da grade de um painel.

    Remove as bordas da grade com uma margem de `margem` pixels para não incluir
    as próprias linhas da grade no recorte. Devolve a ROI e o offset (linha, coluna).
    """
    r0 = int(np.ceil(painel['top']))      + margem
    r1 = int(np.floor(painel['bottom'])) - margem + 1
    c0 = int(np.ceil(painel['grid_x'][0]))    + margem
    c1 = int(np.floor(painel['grid_x'][-1])) - margem + 1
    return rgb[r0:r1, c0:c1], (r0, c0)

def salvar_centros_de_linhas(gy, perfil_h, centros_h, gx, grades_h, centros_v_por_painel):
    """
    Dois gráficos lado a lado: perfil horizontal (imagem inteira) e perfis verticais
    dos três painéis sobrepostos num único eixo.

    O perfil vertical é calculado por painel — as marcas de tempo só existem dentro
    de cada faixa de altura, e seriam diluídas demais no perfil global.
    """
    cores_painel = ['tab:blue', 'tab:orange', 'tab:green']
    fig, (ax_h, ax_v) = plt.subplots(1, 2, figsize=(14, 5))

    # --- horizontal ---
    ax_h.plot(perfil_h, np.arange(len(perfil_h)), color='steelblue', lw=0.8)
    for c in centros_h:
        ax_h.axhline(c, color='red', lw=0.8, ls='--')
    ax_h.invert_yaxis()
    ax_h.set_xlabel('Fração de pixels ativos')
    ax_h.set_ylabel('Linha da imagem')
    ax_h.set_title(f'Perfil horizontal — imagem inteira ({len(perfil_h)} linhas)\n{len(centros_h)} centros detectados')

    # --- vertical: três painéis sobrepostos ---
    for i, (grade_h, (perfil_v, centros_v)) in enumerate(zip(grades_h, centros_v_por_painel)):
        nome = SINAIS[i] if i < len(SINAIS) else f'painel {i}'
        cor  = cores_painel[i]
        ax_v.plot(np.arange(len(perfil_v)), perfil_v, color=cor, lw=0.8,
                  label=f'{nome} (linhas {int(grade_h[0])}–{int(grade_h[-1])}, {len(centros_v)} centros)')
        for c in centros_v:
            ax_v.axvline(c, color=cor, lw=0.8, ls='--', alpha=0.6)
    ax_v.set_xlabel('Coluna')
    ax_v.set_ylabel('Fração de pixels ativos')
    ax_v.set_title('Perfil vertical — por painel\n(calculado na fatia de linhas de cada gráfico)')
    ax_v.legend(fontsize=8)

    fig.suptitle('centros_de_linhas: perfis de borda e centros detectados', fontweight='bold')
    fig.tight_layout()
    fig.savefig(OUTPUT / '1_centros_de_linhas.png', dpi=120)
    plt.close(fig)


def salvar_sequencias_regulares(rgb, grades_h, grades_v_por_painel):
    """
    Mostra o que sequencias_regulares seleciona: apenas as linhas com espaçamento
    regular (a grade dos gráficos), descartando ruídos e linhas espúrias.

    Linhas horizontais (grades da grade vertical da amplitude) em vermelho.
    Linhas verticais (marcas de tempo) em verde, dentro de cada painel.
    """
    fig, ax = plt.subplots(figsize=(9, 11))
    ax.imshow(rgb)

    for grade in grades_h:
        for y in grade:
            ax.axhline(y, color='red', lw=0.8, alpha=0.7)

    for painel_idx, (grade_h, grid_x) in enumerate(zip(grades_h, grades_v_por_painel)):
        for x in grid_x:
            ax.plot([x, x], [grade_h[0], grade_h[-1]], color='lime', lw=0.8, alpha=0.8)

    ax.set_title('sequencias_regulares: grades horizontais (vermelho) e marcas de tempo (verde)',
                 fontsize=9)
    ax.axis('off')
    fig.tight_layout()
    fig.savefig(OUTPUT / '2_sequencias_regulares.png', dpi=120)
    plt.close(fig)


def salvar_detectar_paineis(rgb, paineis):
    """
    Mostra o resultado completo de detectar_paineis: os três painéis delimitados
    com suas caixas, a linha de zero e as marcas de tempo.
    """
    fig, ax = plt.subplots(figsize=(9, 11))
    ax.imshow(rgb)
    cores = ['red', 'dodgerblue', 'orange']

    for nome, painel, cor in zip(SINAIS, paineis, cores):
        x0, x1 = painel['grid_x'][0], painel['grid_x'][-1]
        h = painel['bottom'] - painel['top']
        ax.add_patch(patches.Rectangle(
            (x0, painel['top']), x1 - x0, h,
            fill=False, edgecolor=cor, lw=2,
        ))
        ax.axhline(painel['zero'], color=cor, lw=1, ls='--', alpha=0.8)
        for x in painel['grid_x']:
            ax.plot([x, x], [painel['bottom'], painel['bottom'] + 6], color=cor, lw=1)
        ax.text(x0 + 4, painel['top'] + 14, nome, color=cor, fontsize=11, weight='bold')

    ax.set_title('detectar_paineis: ROIs (caixa), linha zero (--) e marcas de tempo',
                 fontsize=9)
    ax.axis('off')
    fig.tight_layout()
    fig.savefig(OUTPUT / '3_detectar_paineis.png', dpi=120)
    plt.close(fig)


def salvar_recortar_roi(rois):
    """
    Mostra os três recortes finais lado a lado — resultado de recortar_roi.

    Cada ROI contém apenas a área interna da grade, sem eixos nem bordas.
    """
    fig, axes = plt.subplots(3, 1, figsize=(10, 9))
    for ax, (nome, roi) in zip(axes, rois.items()):
        ax.imshow(np.clip(roi, 0, 1))
        ax.set_title(f'{nome}  ({roi.shape[0]}×{roi.shape[1]} px)', fontsize=10)
        ax.axis('off')
    fig.suptitle('recortar_roi: ROIs finais', fontweight='bold')
    fig.tight_layout()
    fig.savefig(OUTPUT / '4_recortar_roi.png', dpi=120)
    plt.close(fig)

def run():
    corr = Correlation(zero_padding=True)

    rgb = np.asarray(plt.imread(FIGURA), dtype=np.float64)
    if rgb.ndim == 3 and rgb.shape[2] == 4:
        rgb = rgb[:, :, :3]
    if rgb.max() > 1.0:
        rgb /= 255.0

    plt.imsave(OUTPUT / '0_original.png', rgb)
    print(f'Imagem carregada: {rgb.shape}')

    # --- bordas para visualização intermédia ---
    cinza = rgb.mean(axis=2)
    suave = corr.apply(cinza, 'gauss')
    gx    = np.abs(corr.apply(suave, 'sobel_x'))
    gy    = np.abs(corr.apply(suave, 'sobel_y'))

    # 1. centros_de_linhas
    perfil_h  = (gy > 0.05).mean(axis=1)
    centros_h = centros_de_linhas(perfil_h, limiar=0.85)

    # grades horizontais necessárias para calcular as fatias dos painéis
    grades_h = sequencias_regulares(centros_h, 20, 35, min_linhas=5, max_faltas=0)

    # perfis verticais calculados por painel (não globalmente)
    centros_v_por_painel = []
    grades_v_por_painel  = []
    for grade_h in grades_h:
        dy, bottom = grade_h[1] - grade_h[0], grade_h[-1]
        top    = max(bottom - 8 * dy, 0)
        faixa  = slice(int(top) + 3, int(bottom) - 2)
        perfil_v = (gx[faixa] > 0.05).mean(axis=0)
        centros_v = centros_de_linhas(perfil_v, limiar=0.90)
        grid_x    = max(sequencias_regulares(centros_v, 50, 80, min_linhas=5), key=len)
        centros_v_por_painel.append((perfil_v, centros_v))
        grades_v_por_painel.append(grid_x)

    salvar_centros_de_linhas(gy, perfil_h, centros_h, gx, grades_h, centros_v_por_painel)
    total_v = sum(len(cv) for _, cv in centros_v_por_painel)
    print(f'centros_de_linhas → {len(centros_h)} horizontais, {total_v} verticais (total nos 3 painéis)')

    # 2. sequencias_regulares
    salvar_sequencias_regulares(rgb, grades_h, grades_v_por_painel)
    print(f'sequencias_regulares → {len(grades_h)} grades horizontais detectadas')

    # 3. detectar_paineis
    paineis, _, _ = detectar_paineis(rgb, corr)
    salvar_detectar_paineis(rgb, paineis)
    print(f'detectar_paineis → {len(paineis)} painéis')

    # 4. recortar_roi + PNGs individuais + metadados
    rois = {}
    metadados = {}
    for nome, painel in zip(SINAIS, paineis):
        roi, (r0, c0) = recortar_roi(rgb, painel)
        rois[nome] = roi
        plt.imsave(OUTPUT / f'{nome}.png', np.clip(roi, 0, 1))
        metadados[nome] = {
            'offset': [int(r0), int(c0)],
            'grid_x': [float(x) for x in painel['grid_x']],
            'zero': float(painel['zero']),
            'dy': float(painel['dy']),
        }
        print(f'  [{nome}]  offset=({r0},{c0})  shape={roi.shape[:2]}')
    salvar_recortar_roi(rois)

    with open(OUTPUT / 'paineis.json', 'w') as f:
        json.dump(metadados, f, indent=2)

    print(f'\nSalvo em {OUTPUT}')


if __name__ == '__main__':
    run()
