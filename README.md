# correlate_func

Implementação de uma **função de correlação 2D** (Requisito 1) e aplicação dela na **reconstrução de sons cardíacos** a partir de um gráfico (Requisito 2).

---

## Conceito

A correlação 2D desliza uma máscara sobre a imagem e calcula, em cada posição, o **produto interno de Frobenius** entre a máscara e a região sob ela — sem inversão do kernel (ao contrário da convolução).

---

## Diagrama de Funcionamento

O diagrama detalhado (funções, parâmetros, máscaras, dados passados entre etapas e imagens de saída) está em [`diagrama_pipeline.excalidraw`](diagrama_pipeline.excalidraw) — abra no [Excalidraw](https://excalidraw.com) ou com a extensão do VS Code.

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

Funções das etapas 1–5: pipeline/etapas.py  ·  Teste da correlação: 00_teste_correlacao.ipynb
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
│   ├── etapas.py                   # Requisito 2: funções das etapas 1–5 (usadas pelos notebooks)
│   │
│   ├── 00_teste_correlacao.ipynb        # Teste do Requisito 1 com as imagens de images/
│   ├── 01_segmentacao_roi.ipynb         # Etapa 1: detecta e recorta os 3 gráficos
│   ├── 02_remocao_elementos_graficos.ipynb  # Etapa 2: remove grade, eixos e rótulos
│   ├── 03_reducao_ruido_e_bordas.ipynb  # Etapa 3: Gaussiano + Sobel via correlation.py
│   ├── 04_extracao_e_amostragem.ipynb   # Etapa 4: extrai a curva e reamostra para 5000 Hz
│   └── 05_exportacao_wav.ipynb          # Etapa 5: grava .wav e versões em loop
│
│   └── output/                     # Gerado pelos notebooks
│       ├── 00_teste_correlacao/    # shapes_* e testpat_*: original, mean, gauss, gauss5, sobel, laplaciano
│       ├── 01_segmentacao/         # ROIs originais + mapa de bordas
│       ├── 02_remocao_elementos/   # ROIs sem grade e sem rótulos
│       ├── 03_ruido_e_bordas/      # Sobel X, Sobel Y, magnitude, curvas suavizadas
│       ├── 04_extracao_amostragem/ # Curvas extraídas + comparação de espectros
│       └── wav/
│           ├── normal.wav          # 0,5 s — PCM 16 bits, 5000 Hz, mono
│           ├── still.wav
│           ├── vsd.wav
│           ├── normal_loop.wav     # ≥ 10 s em loop
│           ├── still_loop.wav
│           └── vsd_loop.wav
│
├── main.py                         # Roda todos os notebooks em ordem
├── diagrama_pipeline.excalidraw    # Diagrama detalhado do fluxo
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

### 2. Rodar o pipeline inteiro

```bash
poetry run python main.py            # executa os notebooks 00 → 05 em ordem
poetry run python main.py 1 2 5      # só as etapas escolhidas (número do notebook)
poetry run python main.py --salvar   # também grava as saídas dentro dos .ipynb
```

O `main.py` executa o código de cada notebook sem abrir janelas (as figuras vão direto para `pipeline/output/`). Se um notebook falhar, ele para e mostra o notebook e a célula do erro. O `--salvar` usa o Jupyter (`poetry run pip install jupyter`). O pipeline completo leva cerca de 2 minutos, a maior parte no teste da correlação com a imagem de 1024x1024.

### 3. Abrir os notebooks

```bash
# Instalar Jupyter caso não tenha
poetry run pip install jupyter

# Iniciar o servidor
poetry run jupyter notebook pipeline/
```

> Execute os notebooks **em ordem** (00 → 05). Cada um importa as funções de `pipeline/etapas.py` (que usa `pipeline/correlation.py`) e grava seus resultados na pasta numerada correspondente em `pipeline/output/`.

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

### Testes (`00_teste_correlacao.ipynb`)

Aplica todas as máscaras em `images/Shapes.png` e `images/testpat.1k.color2.tif` e grava em `pipeline/output/00_teste_correlacao/`:

| nº | Arquivo | Máscara |
|---|---|---|
| 0 | `<img>_0_painel.png` | painel com todas as saídas |
| 1 | `<img>_1_original.png` | — |
| 2–4 | `<img>_2_mean.png`, `_3_gauss.png`, `_4_gauss5.png` | suavização |
| 5–7 | `<img>_5_sobel_x.png`, `_6_sobel_y.png`, `_7_sobel_magnitude.png` | Sobel |
| 8 | `<img>_8_laplacian.png` | Laplaciano |

Também verifica o tamanho da saída com e sem zero-padding, testa uma máscara assimétrica 2x3 e compara o resultado com `scipy.ndimage.correlate` (usado só como referência no teste).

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
