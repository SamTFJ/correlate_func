import json
from pathlib import Path

import numpy as np

# Arquivo com as máscaras, ao lado deste módulo
# (assim funciona independente do diretório de onde o script é chamado)
FILTERS_PATH = Path(__file__).parent / 'filters.json'


class KernelBank:
    """Conjunto de máscaras (kernels) lidas do filters.json."""

    def __init__(self, path=FILTERS_PATH):
        with open(path, 'r') as f:
            self._filters = json.load(f)

    def names(self):
        return list(self._filters.keys())

    def get(self, name):
        # Transforma a máscara do json em np.array
        return np.array(self._filters[name], dtype=np.float64)
