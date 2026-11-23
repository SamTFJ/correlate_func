# correlate_func
Implementação geral de uma função de correlação para processamento de imagens.

- A máscara desliza sobre a imagem de entrada, calculando, em cada ponto, o produto interno de Frobenius entre a máscara e a região da imagem que está sob a máscara.

- A convolução, diferentemente da correlação, inverte a função g(u) = g(-u), desloca g(x-u), multiplica e integra.

# How to run
- Install poetry package manager

- Install dependencies 
```
poetry install
```

- Run test
```
poetry run python -m tests.test_correlation
```

# Estrutura
```
main.py                 executa o pipeline do Requisito 2
pdi/
  kernels.py            KernelBank: máscaras do filters.json (média, Gauss, Sobel, Laplaciano)
  correlation.py        Correlator e correlate_func: correlação 2D do Requisito 1
  grid.py               TimeAxis, Panel e GridDetector: localiza os gráficos e calibra os eixos
  cleaning.py           GraphicsRemover: remove grade, textos, eixos e rótulos
  extraction.py         CurveExtractor: converte a curva em amostras (coluna, linha)
  audio.py              AudioSignal: reamostragem para 5000 Hz e gravação do .wav
  report.py             ReportFigures: imagens intermediárias para o relatório
  pipeline.py           HeartSoundPipeline: junta todas as etapas
tests/
  test_correlation.py   compara a correlação com SciPy e OpenCV
```

# Requisito 2: reconstrução dos áudios da Figura 1
```
poetry run python main.py
```

Lê `images/Figure1.png` e gera:
- `output/wav/normal.wav`, `output/wav/still.wav`, `output/wav/vsd.wav` (5000 Hz, PCM 16 bits, mono, 0,5 s cada)
- `output/figures/`: imagens intermediárias para o relatório
  - `00_sobel_magnitude.png`, `01_rois.png`: bordas (Gaussiano + Sobel) e gráficos detectados
  - `<sinal>_1_original.png` → `_2_sem_grade.png` → `_3_sem_texto_eixos.png` → `_4_curva_suavizada.png` → `_5_curva_extraida.png`
  - `06_comparacao.png`: formas de onda e espectros dos três sinais

Etapas:
1. **ROI**: Gaussiano + Sobel (com a `correlate_func`) localizam as linhas da grade; cada gráfico é uma sequência de linhas horizontais igualmente espaçadas (25% cada) e 11 linhas verticais (0,05 s cada).
2. **Grade**: pixels cinza claro (sem saturação) viram branco.
3. **Textos e eixos**: só a "azulidade" da imagem é mantida (some o texto preto); os rótulos azuis (S1, S2, SM, VSD, systole) são componentes conexos estreitos, separados da curva.
4. **Sinal**: Gaussiano no mapa de azul, um ponto por coluna (centro do traço, ou o extremo nos picos), conversão pixel → (tempo, %) pela grade e interpolação linear para 5000 Hz.
5. **Exportação**: 100% da escala do gráfico = fundo de escala do PCM 16 bits.

Os valores numéricos dos rótulos de tempo (ex: 5.665 s, passo 0.05 s) estão em `FIGURE1_SIGNALS` no `pdi/pipeline.py`, transcritos da figura; a posição de cada rótulo em pixels é detectada automaticamente.
