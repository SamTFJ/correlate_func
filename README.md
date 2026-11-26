# correlate_func

Implementação de uma **função de correlação 2D** (Requisito 1) e aplicação dela na **reconstrução de sons cardíacos** a partir de um gráfico (Requisito 2).

---

## Conceito

A correlação 2D desliza uma máscara sobre a imagem e calcula, em cada posição, o **produto interno de Frobenius** entre a máscara e a região sob ela — sem inversão do kernel (ao contrário da convolução).

---

## Diagrama de Funcionamento

O diagrama interativo está em [`pipeline/diagrama_pipeline.excalidraw`](pipeline/diagrama_pipeline.excalidraw) — abra no [Excalidraw](https://excalidraw.com) ou com a extensão do VS Code.

```
images/Figure1.png
       │
       ▼
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│  1. Segmentação │───▶│  2. Remoção de  │───▶│  3. Redução de  │───▶│  4. Extração    │───▶│  5. Exportação  │
│      da ROI     │    │   Elementos     │    │     Ruído       │    │   do Sinal      │    │     .wav        │
│                 │    │   Gráficos      │    │   e Bordas      │    │                 │    │                 │
│ Gaussiano+Sobel │    │ Grade, eixos,   │    │ Gaussiano no    │    │ pixel→(t, amp)  │    │ PCM 16 bits     │
│ (correlation.py)│    │ rótulos S1,S2…  │    │ mapa de azul    │    │ interpol. 5000Hz│    │ 5000 Hz, mono   │
│ → 3 ROIs        │    │ → ROI limpa     │    │ → curva isolada │    │ → amostras      │    │ + loop ≥ 10 s   │
└─────────────────┘    └─────────────────┘    └─────────────────┘    └─────────────────┘    └─────────────────┘
       │                       │                       │
       └───────────────────────┴───────────────────────┘
                   correlation.py  (Correlator / correlate_func / KernelBank ← filters.json)
```

---

## Estrutura

```
correlate_func/
├── images/                         # Imagens de entrada
│   ├── Figure1.png                 # Figura principal do artigo (3 gráficos cardíacos)
│   ├── Shapes.png                  # Imagem de teste para a correlação
│   └── testpat.1k.color2.tif       # Imagem de teste colorida
│
├── pipeline/                       # Código e notebooks
│   ├── correlation.py              # Requisito 1: Correlator, correlate_func, KernelBank
│   ├── filters.json                # Máscaras: mean, gauss, gauss5, sobel_x, sobel_y, laplacian
│   ├── diagrama_pipeline.excalidraw# Diagrama interativo do fluxo
│   │
│   ├── 01_segmentacao_roi.ipynb         # Etapa 1: detecta e recorta os 3 gráficos
│   ├── 02_remocao_elementos_graficos.ipynb  # Etapa 2: remove grade, eixos e rótulos
│   ├── 03_reducao_ruido_e_bordas.ipynb  # Etapa 3: Gaussiano + Sobel via correlation.py
│   ├── 04_extracao_e_amostragem.ipynb   # Etapa 4: extrai a curva e reamostra para 5000 Hz
│   └── 05_exportacao_wav.ipynb          # Etapa 5: grava .wav e versões em loop
│
│   └── output/                     # Gerado pelos notebooks
│       ├── 01_segmentacao/         # ROIs originais + mapa de bordas
│       ├── 02_remocao_elementos/   # ROIs sem grade e sem rótulos
│       ├── 03_ruido_e_bordas/      # Sobel X, Sobel Y, magnitude, curvas suavizadas
│       ├── 04_extracao_amostragem/ # Curvas extraídas + comparação de espectros
│       ├── figures/                # Conjunto completo de figuras intermediárias
│       └── wav/
│           ├── normal.wav          # 0,5 s — PCM 16 bits, 5000 Hz, mono
│           ├── still.wav
│           ├── vsd.wav
│           ├── normal_loop.wav     # ≥ 10 s em loop
│           ├── still_loop.wav
│           └── vsd_loop.wav
│
├── pyproject.toml
├── poetry.toml                     # Configura .venv local
└── poetry.lock
```

---

## Como Usar

### 1. Instalar dependências

```bash
poetry install --no-root
```

> O ambiente virtual é criado em `.venv/` na raiz do projeto (configurado via `poetry.toml`).

### 2. Abrir os notebooks

```bash
# Instalar Jupyter caso não tenha
poetry run pip install jupyter

# Iniciar o servidor
poetry run jupyter notebook pipeline/
```

> Execute os notebooks **em ordem** (01 → 05). Cada um usa diretamente `pipeline/correlation.py` e grava seus resultados em `pipeline/output/`.

---

## Requisito 1 — Correlação 2D (`correlation.py`)

| Símbolo | Descrição |
|---|---|
| `Correlator` | Classe que aplica a correlação 2D com ou sem zero-padding |
| `correlate_func(img, kernel, zero_ext=True)` | Atalho funcional para `Correlator().apply()` |
| `KernelBank` | Carrega as máscaras de `filters.json` |

**Máscaras disponíveis** (`filters.json`): `mean`, `gauss`, `gauss5`, `sobel_x`, `sobel_y`, `laplacian`

### Exemplo

```python
from pipeline.correlation import correlate_func

suavizada = correlate_func(imagem, 'gauss')
bordas_x  = correlate_func(suavizada, 'sobel_x')
```

---

## Requisito 2 — Reconstrução dos Áudios

Lê `images/Figure1.png` e gera os 6 arquivos `.wav` em `pipeline/output/wav/`:

| Arquivo | Duração | Descrição |
|---|---|---|
| `normal.wav` | 0,5 s | Sinal cardíaco normal |
| `still.wav` | 0,5 s | Sinal cardíaco em repouso |
| `vsd.wav` | 0,5 s | Sinal com VSD (sopro) |
| `normal_loop.wav` | ≥ 10 s | Loop do sinal normal |
| `still_loop.wav` | ≥ 10 s | Loop do sinal em repouso |
| `vsd_loop.wav` | ≥ 10 s | Loop do sinal com VSD |

**Parâmetros de áudio:** 5000 Hz · 16 bits PCM · mono

Os rótulos de tempo (ex.: `5.665 s`, passo `0.05 s`) estão hardcoded no notebook 05 e transcritos da figura; as posições em pixels são detectadas automaticamente pelas linhas da grade.
