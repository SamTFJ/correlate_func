# correlate_func

Trabalho prático de Processamento Digital de Imagens:

- **Requisito 1:** uma função de **correlação 2D não normalizada** escrita do zero, só com NumPy ([pipeline/correlation.py](pipeline/correlation.py)).
- **Requisito 2:** usar essa correlação para **reconstruir os sons cardíacos** dos três gráficos de [images/Figure1.png](images/Figure1.png) (normal, *still*, VSD). A saída são arquivos `.wav` de 5000 Hz, 16 bits PCM, mono.

> Para ver como cada função funciona, passo a passo, com desenhos, valores reais e imagens de cada etapa, abra [`diagrama_pipeline.excalidraw`](diagrama_pipeline.excalidraw) no [Excalidraw](https://excalidraw.com) ou com a extensão do VS Code. Este README é o resumo.

---

## Visão geral

```
images/Figure1.png (867×707 RGB, 3 gráficos)
        │
        ▼
 1_roi.py ──────────► 2_remove.py ────────► 3_noise.py ─────────► 4_extract.py ─────────► 5_wav.py
 acha a grade de      tira a grade, o       Gauss + Sobel:        1 ponto por coluna,     PCM 16 bits,
 cada gráfico e       texto e os rótulos;   suaviza e realça      pixel → (tempo, amp),   .wav de 0,5 s
 recorta as 3 ROIs    sobra só a curva      o traço               interpolação a 5000 Hz  + loop de 10 s
        │                                         │
        └──── paineis.json (offset, grid_x, zero, dy) ──────────────► 4_extract.py / 5_wav.py

 correlation.py (Correlation + filters.json) é usado pelas etapas 0, 1, 2 e 3
 0_correlation_test.py compara a correlação própria com scipy e OpenCV
```

As etapas só se comunicam **pelo disco**: cada script lê o que o anterior salvou em `output/` e grava os seus resultados na própria pasta. Por isso dá para rodar uma etapa sozinha, desde que as anteriores já tenham rodado pelo menos uma vez.

---

## Estrutura

```
correlate_func/
├── main.py                       # roda as etapas 0 → 5 em ordem (ou só as escolhidas)
├── diagrama_pipeline.excalidraw  # explicação detalhada, função por função
├── images/
│   ├── Figure1.png               # figura com os 3 gráficos cardíacos (entrada do Requisito 2)
│   ├── Shapes.png                # imagem de teste da correlação (400×800)
│   └── testpat.1k.color2.tif     # imagem de teste da correlação (1024×1024)
├── pipeline/
│   ├── correlation.py            # Requisito 1: classe Correlation
│   ├── filters.json              # máscaras: mean, gauss, sobel_x, sobel_y (todas 3×3)
│   ├── 0_correlation_test.py     # Etapa 0: valida a correlação contra scipy e cv2
│   ├── 1_roi.py                  # Etapa 1: segmentação das 3 ROIs
│   ├── 2_remove.py               # Etapa 2: remoção de elementos gráficos
│   ├── 3_noise.py                # Etapa 3: redução de ruído e realce de bordas
│   ├── 4_extract.py              # Etapa 4: extração e reamostragem do sinal
│   └── 5_wav.py                  # Etapa 5: exportação WAV
├── output/                       # gerado pelo pipeline
│   ├── 0_correlation_test/       # mean.png, gauss.png, sobel_x.png, sobel_y.png
│   ├── 1_roi/                    # normal/still/vsd.png, paineis.json, figuras 0_ a 4_
│   ├── 2_remove_el/              # <sinal>_limpa.png, 1_etapas_remocao.png
│   ├── 3_noise_reduction/        # <sinal>_suavizada.png, <sinal>_bordas.png
│   ├── 4_extraction/             # <sinal>_curva.png, <sinal>_forma_de_onda.png, comparacao.png
│   └── wav/                      # <sinal>.wav, <sinal>_loop.wav
├── pyproject.toml
├── poetry.toml                   # cria o .venv dentro do projeto
└── poetry.lock
```

---

## Como usar

### 1. Instalar

Precisa de Python ≥ 3.14 e [Poetry](https://python-poetry.org/).

```bash
poetry install --no-root
```

O ambiente virtual fica em `.venv/` na raiz do projeto (configurado em `poetry.toml`). Dependências: `numpy`, `matplotlib`, `scipy` e `opencv-python`. O scipy e o OpenCV só são usados como referência na Etapa 0 e, na Etapa 2, para os componentes conexos (`scipy.ndimage`).

### 2. Rodar

```bash
poetry run python main.py          # todas as etapas, 0 → 5
poetry run python main.py 1 2 3    # só as etapas escolhidas (sempre na ordem 0 → 5)
poetry run python pipeline/4_extract.py   # um script sozinho
```

O `main.py` muda o matplotlib para o backend `Agg`, então nenhuma janela é aberta e todas as figuras vão direto para `output/`. Para cada etapa ele imprime o tempo gasto e um resumo (número de painéis, pixels removidos, amostras geradas etc.).

> A correlação é um laço duplo em Python puro, como pede o Requisito 1, então é a parte lenta. A Etapa 0 (imagem de 1024×1024) e a Etapa 1 (Figure1 inteira) são as que mais demoram.

---

## Requisito 1 — Correlação 2D (`pipeline/correlation.py`)

$$g(i, j) = \sum_{u=0}^{m-1} \sum_{v=0}^{n-1} f(i+u,\ j+v)\cdot w(u, v)$$

A máscara desliza sobre a imagem e, em cada posição, soma os produtos ponto a ponto. Diferente da convolução, a máscara **não é girada**. A operação é **não normalizada**: o resultado é a soma bruta dos produtos, sem dividir pela energia da janela, e por isso pode ser negativo (Sobel).

| Método | O que faz |
|---|---|
| `Correlation(zero_padding=True)` | `True`: saída do mesmo tamanho da entrada, com bordas preenchidas com zeros. `False`: só onde a máscara cabe inteira, `(h−m+1)×(w−n+1)` |
| `load(source)` | Converte para `float64` 2D. Aceita um `ndarray`, um caminho de imagem (convertido para cinza pela média dos canais) ou o nome de um kernel de `filters.json` |
| `_zero_extend(image, m, n)` | Zero-padding feito à mão (sem `np.pad`). Com máscara de tamanho par, o pixel a mais vai para baixo/direita |
| `apply(image, kernel)` | Aplica a correlação. Os dois argumentos passam por `load()` |

```python
from correlation import Correlation   # com pipeline/ no sys.path

corr  = Correlation(zero_padding=True)
suave = corr.apply('images/Shapes.png', 'gauss')
gx    = corr.apply(suave, 'sobel_x')
```

**Máscaras** (`filters.json`, todas 3×3):

| Nome | Máscara | Uso |
|---|---|---|
| `mean` | todos os 9 valores = 1/9 | média, passa-baixa uniforme |
| `gauss` | `[1 2 1; 2 4 2; 1 2 1] / 16` | suavização gaussiana (binomial) |
| `sobel_x` | `[-1 0 1; -2 0 2; -1 0 1]` | bordas verticais |
| `sobel_y` | `[-1 -2 -1; 0 0 0; 1 2 1]` | bordas horizontais |

**Validação** (`0_correlation_test.py`): aplica os 4 filtros em `Shapes.png` e `testpat.1k.color2.tif` e compara com `scipy.signal.correlate2d(mode='same', boundary='fill')` e `cv2.filter2D(borderType=BORDER_CONSTANT)`. Para cada filtro sai uma figura (Original | Nossa impl. | scipy | cv2) com a mesma escala de cinza nas três implementações. O erro máximo em relação ao scipy é **0**.

---

## Requisito 2 — Da figura ao áudio

| Etapa | Script | O que faz | Saída |
|---|---|---|---|
| 1 | `1_roi.py` | Gauss + \|Sobel\| na figura. Linhas que atravessam o gráfico inteiro e se repetem com espaçamento constante são a grade (`centros_de_linhas`, `sequencias_regulares`). Daí saem topo (+100 %), zero (0 %), base (−100 %) e as marcas de tempo de cada painel (`detectar_paineis`), e a área interna é recortada com margem de 2 px (`recortar_roi`) | 3 ROIs + `paineis.json` |
| 2 | `2_remove.py` | Pixels claros e sem cor (a grade) viram branco. Fica só o que é azul (`B − max(R,G)` suavizado com Gauss, limiar 0.12), o que já elimina o texto preto. Dos componentes conexos (8-conexos), fica a curva, que atravessa mais de 10 % da largura, mais os pedaços a até 2 px dela. Os rótulos S1, S2, SM, VSD e *systole* saem | `<sinal>_limpa.png` |
| 3 | `3_noise.py` | Inverte a imagem (fundo = 0, para combinar com o zero-padding). Suaviza com Gauss, calcula a magnitude do Sobel `√(gx²+gy²)` e faz o realce `suave − 0.1·\|∇\|`, que afina o traço | `<sinal>_suavizada.png`, `<sinal>_bordas.png` (realce) |
| 4 | `4_extract.py` | Escolhe 1 ponto por coluna: o centro de massa, ou a ponta do traço em picos e vales para não achatá-los. Converte pixel → tempo (pelo `grid_x` e por `TEMPO_INICIAL`, com 50 ms entre marcas) e pixel → amplitude (`dy` = 25 %). Depois interpola linearmente em 5000 Hz: 0,5 s = 2500 amostras | figuras da curva e da forma de onda |
| 5 | `5_wav.py` | Refaz a extração da etapa 4 e converte para int16 (`× 32767`). Grava com o módulo `wave` (mono, 16 bits, 5000 Hz) e repete o trecho 20× para a versão em loop | 6 arquivos `.wav` |

### Arquivos de áudio (`output/wav/`)

| Arquivo | Duração | Conteúdo |
|---|---|---|
| `normal.wav` | 0,5 s | coração normal: S1 e S2 |
| `still.wav` | 0,5 s | S1, S2 e sopro de Still (sopro sistólico inocente, "SM" na figura) |
| `vsd.wav` | 0,5 s | comunicação interventricular (VSD): sopro holossistólico entre S1 e S2 |
| `normal_loop.wav`, `still_loop.wav`, `vsd_loop.wav` | 10 s | o trecho de 0,5 s repetido 20 vezes |

Parâmetros: **5000 Hz · 16 bits PCM · mono**. A amplitude segue a escala do gráfico (100 % = fundo de escala do int16), sem normalização. Os picos ficam em torno de 42 % a 74 %.

---

## Limitações conhecidas

- **Instantes iniciais fixos no código:** `TEMPO_INICIAL` em `4_extract.py` e `5_wav.py` foi transcrito à mão dos rótulos do eixo de tempo da figura (`t0` de cada gráfico, passo de 0,05 s). As posições em pixels são detectadas automaticamente, mas os valores em segundos não.
- **Limiares calibrados para a Figure1:** borda > 0.05, perfis 0.85/0.90, grade com saturação < 0.10 e brilho > 0.55, azul > 0.12, largura mínima de 10 %, realce `k = 0.1`. Uma figura com outra resolução ou outras cores exige revisar esses valores (a lista completa está na seção H do diagrama).
- **Código duplicado:** `carregar_curva`, `extrair_curva` e `reamostrar_sinal` estão copiados entre as etapas 4 e 5, porque nomes de módulo que começam com dígito não podem ser importados com `import`. Uma mudança em um precisa ser repetida no outro.
- **Loops sem crossfade:** a emenda a cada 0,5 s pode gerar um pequeno clique.
