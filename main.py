"""
Roda o pipeline inteiro: executa os notebooks de pipeline/ em ordem (00 → 05).

Uso:
    python main.py              # roda todos os notebooks
    python main.py 1 2 3        # roda só as etapas escolhidas (pelo número)
    python main.py --salvar     # também grava as saídas dentro dos .ipynb (requer nbconvert)

Por padrão o código de cada notebook é executado direto no Python (sem Jupyter),
com o matplotlib em modo não interativo: as figuras são gravadas em
pipeline/output/ e as janelas não abrem. Se um notebook falhar, a execução
para e mostra em qual notebook e célula ocorreu o erro.
"""
import argparse
import json
import os
import sys
import time
import traceback
from pathlib import Path

PIPELINE_DIR = Path(__file__).resolve().parent / 'pipeline'


def listar_notebooks(etapas=None):
    """Notebooks NN_*.ipynb em ordem; filtra pelos números pedidos, se houver."""
    notebooks = sorted(PIPELINE_DIR.glob('[0-9][0-9]_*.ipynb'))
    if etapas:
        notebooks = [nb for nb in notebooks if int(nb.name[:2]) in etapas]
    return notebooks


def executar_codigo(notebook):
    """Executa as células de código do notebook em um namespace novo."""
    import matplotlib.pyplot as plt

    celulas = json.loads(notebook.read_text(encoding='utf-8'))['cells']
    namespace = {'__name__': '__main__'}
    for i, celula in enumerate(celulas):
        if celula['cell_type'] != 'code':
            continue
        codigo = ''.join(celula['source'])
        try:
            exec(compile(codigo, f'{notebook.name} [célula {i}]', 'exec'), namespace)
        finally:
            plt.close('all')


def executar_com_nbconvert(notebook):
    """Executa via Jupyter e grava as saídas (textos e figuras) no próprio .ipynb."""
    import nbformat
    from nbconvert.preprocessors import ExecutePreprocessor

    nb = nbformat.read(notebook, as_version=4)
    ExecutePreprocessor(timeout=1200).preprocess(nb, {'metadata': {'path': str(PIPELINE_DIR)}})
    nbformat.write(nb, notebook)


def main():
    parser = argparse.ArgumentParser(description='Executa os notebooks do pipeline em ordem.')
    parser.add_argument('etapas', nargs='*', type=int, help='números dos notebooks (padrão: todos)')
    parser.add_argument('--salvar', action='store_true', help='grava as saídas nos .ipynb (requer nbconvert)')
    args = parser.parse_args()

    notebooks = listar_notebooks(args.etapas)
    if not notebooks:
        sys.exit('Nenhum notebook encontrado para as etapas pedidas.')

    if not args.salvar:
        import matplotlib
        matplotlib.use('Agg')  # sem janelas: as figuras só são gravadas em arquivo
    os.chdir(PIPELINE_DIR)     # os notebooks esperam rodar a partir de pipeline/
    sys.path.insert(0, str(PIPELINE_DIR))

    inicio_total = time.perf_counter()
    for n, notebook in enumerate(notebooks, start=1):
        print(f'\n[{n}/{len(notebooks)}] {notebook.name}', flush=True)
        inicio = time.perf_counter()
        try:
            if args.salvar:
                executar_com_nbconvert(notebook)
            else:
                executar_codigo(notebook)
        except Exception:
            traceback.print_exc()
            sys.exit(f'\nFalhou em {notebook.name}. Execução interrompida.')
        print(f'    ok ({time.perf_counter() - inicio:.1f} s)', flush=True)

    print(f'\nPipeline concluído em {time.perf_counter() - inicio_total:.1f} s. '
          f'Resultados em {PIPELINE_DIR.relative_to(Path.cwd().parent) / "output"}/')


if __name__ == '__main__':
    main()
