"""
Gera normal.wav, still.wav e vsd.wav a partir da Figura 1 do artigo.

Uso:
  poetry run python main.py
"""
from pdi import HeartSoundPipeline

if __name__ == '__main__':
    HeartSoundPipeline().run()
