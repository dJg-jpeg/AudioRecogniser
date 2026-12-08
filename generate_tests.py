import os
import librosa
import numpy as np
import soundfile as sf
from pathlib import Path
from scipy.signal import butter, lfilter

TEST_VARIANTS = "test_variants"
FRAGMENTS = "test_fragments"
SAMPLE_RATE = 22050

os.makedirs(TEST_VARIANTS, exist_ok=True)


def add_white_noise(y, noise_level=0.02):
    noise = np.random.normal(0, noise_level, y.shape)
    return y + noise


def pitch_shift(y, sr, n_steps):
    return librosa.effects.pitch_shift(y, sr=sr, n_steps=n_steps)


def time_stretch(y, rate):
    stft = librosa.stft(y)
    stretched_stft = librosa.phase_vocoder(stft, rate=rate)
    return librosa.istft(stretched_stft)


def butter_bandpass(lowcut, highcut, fs, order=6):
    nyq = 0.5 * fs  # Nyquist frequency
    low = lowcut / nyq
    high = highcut / nyq
    return butter(order, [low, high], btype="band")


def bandpass_filter(data, lowcut=300.0, highcut=3400.0, fs=22050, order=6):
    b, a = butter_bandpass(lowcut, highcut, fs, order=order)
    y = lfilter(b, a, data)
    return y


def save_variant(y, sr, path):
    sf.write(path, y, sr)


def generate_variants():
    for file in Path(FRAGMENTS).glob("*.mp3"):
        name = file.stem
        y, sr = librosa.load(file, sr=SAMPLE_RATE)

        # Оригінал
        save_variant(y, sr, f"{TEST_VARIANTS}/{name}_original.wav")

        # Додавання шуму
        save_variant(add_white_noise(y), sr, f"{TEST_VARIANTS}/{name}_noise.wav")

        # Pitch shift
        save_variant(pitch_shift(y, sr, 2), sr, f"{TEST_VARIANTS}/{name}_pitch_up.wav")
        save_variant(
            pitch_shift(y, sr, -2), sr, f"{TEST_VARIANTS}/{name}_pitch_down.wav"
        )

        # Time-stretch
        save_variant(time_stretch(y, 1.1), sr, f"{TEST_VARIANTS}/{name}_faster.wav")
        save_variant(time_stretch(y, 0.9), sr, f"{TEST_VARIANTS}/{name}_slower.wav")

        # Limited quality
        save_variant(bandpass_filter(y), sr, f"{TEST_VARIANTS}/{name}_phone.wav")

    print(f"[INFO] Generated in '{TEST_VARIANTS}'")


if __name__ == "__main__":
    generate_variants()
