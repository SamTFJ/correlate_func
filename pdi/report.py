import numpy as np
import matplotlib.pyplot as plt


class ReportFigures:
    """Gera as imagens intermediárias do pipeline para o relatório."""

    def __init__(self, out_dir):
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)

    def save_image(self, filename, image, cmap=None):
        plt.imsave(self.out_dir / filename, np.clip(image, 0, 1), cmap=cmap)

    def panels(self, filename, rgb, panels, names):
        fig, ax = plt.subplots(figsize=(8, 10))
        ax.imshow(rgb)
        for name, p in zip(names, panels):
            ax.add_patch(plt.Rectangle((p.left, p.top), p.right - p.left, p.bottom - p.top,
                                       fill=False, ec='red', lw=1.5))
            ax.axhline(p.zero, color='orange', lw=0.8, ls='--')
            for x in p.grid_x:
                ax.plot([x, x], [p.bottom, p.bottom + 6], color='green', lw=1)
            ax.text(p.left + 5, p.top + 15, name, color='red', fontsize=12, weight='bold')
        ax.set_title('ROIs detectadas (vermelho), linha de 0% (laranja), marcas de tempo (verde)')
        ax.axis('off')
        self._save(fig, filename)

    def overlay(self, filename, roi, xs, ys, title):
        fig, ax = plt.subplots(figsize=(10, 3.5))
        ax.imshow(roi)
        ax.plot(xs, ys, color='red', lw=0.7)
        ax.set_title(title)
        ax.axis('off')
        self._save(fig, filename)

    def comparison(self, filename, signals):
        fig, axes = plt.subplots(len(signals), 2, figsize=(14, 9))
        for row, s in zip(axes, signals):
            row[0].plot(s.t, s.samples * 100, lw=0.7)
            row[0].set_xlim(s.t[0], s.t[-1])
            row[0].set_ylim(-100, 100)
            row[0].set_ylabel('%')
            row[0].set_title(f'{s.name}: forma de onda (fs = {s.fs} Hz)')
            row[0].grid(alpha=0.3)

            spectrum = np.abs(np.fft.rfft(s.samples * np.hanning(s.samples.size)))
            freqs = np.fft.rfftfreq(s.samples.size, 1 / s.fs)
            row[1].plot(freqs, 20 * np.log10(spectrum / spectrum.max() + 1e-9), lw=0.7)
            row[1].set_xlim(0, 800)
            row[1].set_ylim(-60, 2)
            row[1].set_ylabel('dB')
            row[1].set_title(f'{s.name}: espectro de magnitude')
            row[1].grid(alpha=0.3)
        axes[-1][0].set_xlabel('tempo (s)')
        axes[-1][1].set_xlabel('frequência (Hz)')
        self._save(fig, filename)

    def _save(self, fig, filename):
        fig.tight_layout()
        fig.savefig(self.out_dir / filename, dpi=120)
        plt.close(fig)
