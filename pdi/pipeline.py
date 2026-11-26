"""
Requisito 2: reconstrução dos sinais de áudio (.wav) a partir da Figura 1 do artigo
(Normal, Still e VSD).

Etapas:
  1. Segmentação das ROIs (os três gráficos) usando Gaussiano + Sobel   -> GridDetector
  2. Remoção da grade, dos eixos e dos textos/rótulos                  -> GraphicsRemover
  3. Redução de ruído (Gaussiano) e limiarização da curva              -> GraphicsRemover
  4. Mapeamento pixel -> (tempo, amplitude) e reamostragem para 5000 Hz -> CurveExtractor, Panel, AudioSignal
  5. Gravação dos arquivos .wav (PCM 16 bits, mono)                    -> AudioSignal
"""
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt

from pdi.audio import FS, AudioSignal
from pdi.cleaning import GraphicsRemover
from pdi.correlation import Correlator
from pdi.extraction import CurveExtractor
from pdi.grid import GridDetector, TimeAxis
from pdi.report import ReportFigures

ROOT = Path(__file__).parent.parent

# Gráficos de cima para baixo na Figura 1, com o eixo temporal de cada um
FIGURE1_SIGNALS = {
    'normal': TimeAxis(t0=5.665, step=0.050),
    'still':  TimeAxis(t0=1.345, step=0.050),
    'vsd':    TimeAxis(t0=1.085, step=0.050),
}


class HeartSoundPipeline:

    def __init__(self, figure_path=ROOT / 'images' / 'Figure1.png',
                 output_dir=ROOT / 'output', signals=FIGURE1_SIGNALS, fs=FS):
        self.figure_path = Path(figure_path)
        self.output_dir = Path(output_dir)
        self.signals = signals
        self.fs = fs

        correlator = Correlator()
        self.detector = GridDetector(correlator)
        self.remover = GraphicsRemover(correlator)
        self.extractor = CurveExtractor()
        self.figures = ReportFigures(self.output_dir / 'figures')

    def run(self):
        wav_dir = self.output_dir / 'wav'
        wav_dir.mkdir(parents=True, exist_ok=True)

        rgb = plt.imread(self.figure_path)[:, :, :3].astype(np.float64)
        panels = self.segment(rgb)

        results = []
        for (name, axis), panel in zip(self.signals.items(), panels):
            signal = self.process_panel(rgb, name, panel, axis)
            path = wav_dir / f'{name}.wav'
            signal.write_wav(path)
            print(f'  5. Gravado {path.relative_to(ROOT)}')
            results.append(signal)

        self.figures.comparison('06_comparacao.png', results)
        print(f'\nFiguras intermediárias em {self.figures.out_dir.relative_to(ROOT)}/')
        return results

    def segment(self, rgb):
        print('1. Detectando bordas (Gaussiano + Sobel) e segmentando os gráficos...')
        gx, gy = self.detector.edge_maps(rgb.mean(axis=2))
        magnitude = np.hypot(gx, gy)
        self.figures.save_image('00_sobel_magnitude.png', magnitude / magnitude.max(), cmap='gray')

        panels = self.detector.find_panels(gx, gy)
        if len(panels) != len(self.signals):
            raise RuntimeError(f'Esperava {len(self.signals)} gráficos, encontrei {len(panels)}')
        self.figures.panels('01_rois.png', rgb, panels, list(self.signals))
        return panels

    def process_panel(self, rgb, name, panel, axis):
        print(f'\n[{name}] ROI linhas {panel.top:.0f}-{panel.bottom:.0f}, '
              f'colunas {panel.left:.0f}-{panel.right:.0f}, '
              f'{panel.dy:.1f} px por 25%, {panel.px_per_step:.1f} px por {axis.step} s')

        # Margem de 2 px para deixar a moldura de fora
        roi, offset = panel.crop(rgb, margin=2)
        self.figures.save_image(f'{name}_1_original.png', roi)

        print('  2. Removendo grade, eixos e textos...')
        no_grid = self.remover.remove_grid(roi)
        self.figures.save_image(f'{name}_2_sem_grade.png', no_grid)
        result = self.remover.remove_text_and_axes(no_grid)
        self.figures.save_image(f'{name}_3_sem_texto_eixos.png', result.clean)
        self.figures.save_image(f'{name}_4_curva_suavizada.png',
                                1 - result.curve / result.curve.max(), cmap='gray')
        print(f'     {int(result.text_mask.sum())} pixels de rótulos azuis removidos')

        print('  3/4. Extraindo e reamostrando o sinal...')
        xs, ys = self.extractor.extract(result.curve)
        self.figures.overlay(f'{name}_5_curva_extraida.png', roi, xs, ys,
                             f'{name}: curva extraída (vermelho) sobre a ROI original')
        t, amplitude = panel.to_signal(xs, ys, offset, axis)
        duration = panel.duration(axis)
        signal = AudioSignal.from_points(name, t, amplitude, axis.t0, duration, self.fs)
        print(f'     {len(xs)} pontos extraídos -> {signal.samples.size} amostras '
              f'({axis.t0:.3f} s a {axis.t0 + duration:.3f} s, duração {duration:.3f} s)')
        return signal
