import wave
from dataclasses import dataclass

import numpy as np

# Parâmetros do áudio exigidos na especificação
FS = 5000          # amostras por segundo
SAMPLE_WIDTH = 2   # 16 bits por amostra
CHANNELS = 1       # mono


@dataclass
class AudioSignal:
    """Sinal amostrado uniformemente, com amplitude em [-1, 1]."""
    name: str
    t: np.ndarray
    samples: np.ndarray
    fs: int = FS

    @classmethod
    def from_points(cls, name, t, amplitude, t0, duration, fs=FS):
        # Interpolação linear para uma grade de tempo uniforme com frequência fs
        t_out = t0 + np.arange(int(round(duration * fs))) / fs
        return cls(name=name, t=t_out, samples=np.interp(t_out, t, amplitude), fs=fs)

    def write_wav(self, path):
        # Quantização em 16 bits PCM: 100% da escala do gráfico = fundo de escala
        pcm = np.round(np.clip(self.samples, -1, 1) * 32767).astype('<i2')
        with wave.open(str(path), 'wb') as f:
            f.setnchannels(CHANNELS)
            f.setsampwidth(SAMPLE_WIDTH)
            f.setframerate(self.fs)
            f.writeframes(pcm.tobytes())
