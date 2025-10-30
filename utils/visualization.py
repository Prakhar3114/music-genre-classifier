import matplotlib.pyplot as plt
import librosa.display
import numpy as np

def generate_spectrogram(y, sr):
    fig, ax = plt.subplots(figsize=(8, 3))
    S = librosa.feature.melspectrogram(y=y, sr=sr, n_mels=128)
    S_dB = librosa.power_to_db(S, ref=np.max)
    img = librosa.display.specshow(S_dB, sr=sr, x_axis='time', y_axis='mel', ax=ax, cmap='magma')
    ax.set(title='Mel Spectrogram')
    plt.colorbar(img, ax=ax, format='%+2.0f dB')
    plt.tight_layout()
    return fig


def generate_waveform(y, sr):
    fig, ax = plt.subplots(figsize=(8, 3))
    librosa.display.waveshow(y, sr=sr, color='cyan')
    ax.set(title='Waveform')
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Amplitude")
    plt.tight_layout()
    return fig
