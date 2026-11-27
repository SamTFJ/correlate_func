"""
Roda o pipeline inteiro: executa os scripts de pipeline/ em ordem (0 → 5).

Uso:
    python main.py              # roda todos os passos
    python main.py 1 3 5        # roda só os passos escolhidos
"""
import argparse
import importlib
import sys
import time
from pathlib import Path

PIPELINE_DIR = Path(__file__).resolve().parent / 'pipeline'

SCRIPTS = [
    (0, '0_correlation_test'),
    (1, '1_roi'),
    (2, '2_remove'),
    (3, '3_noise'),
    (4, '4_extract'),
    (5, '5_wav'),
]


def main():
    parser = argparse.ArgumentParser(description='Executa os scripts do pipeline em ordem.')
    parser.add_argument('etapas', nargs='*', type=int, help='números dos passos (padrão: todos)')
    args = parser.parse_args()

    import matplotlib
    matplotlib.use('Agg')

    sys.path.insert(0, str(PIPELINE_DIR))

    passos = SCRIPTS
    if args.etapas:
        passos = [(n, m) for n, m in SCRIPTS if n in args.etapas]

    if not passos:
        sys.exit('Nenhum passo encontrado para as etapas pedidas.')

    inicio_total = time.perf_counter()
    for n, modulo in passos:
        print(f'\n{"="*60}')
        print(f'Etapa {n}: {modulo}')
        print(f'{"="*60}')
        inicio = time.perf_counter()
        mod = importlib.import_module(modulo)
        if hasattr(mod, 'run'):
            mod.run()
        print(f'  ok ({time.perf_counter() - inicio:.1f} s)')

    print(f'\n{"="*60}')
    print(f'Pipeline concluído em {time.perf_counter() - inicio_total:.1f} s.')


if __name__ == '__main__':
    main()
