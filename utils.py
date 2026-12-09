from pathlib import Path
import librosa
import numpy as np

def load_fixed_clip(fpath: Path, target_sr: int = 1000, target_samples: int = 3000) -> np.ndarray:
    y, _ = librosa.load(fpath, sr=target_sr, mono=True)
    # Truncate samples if # of samples is greater than 3000
    if len(y) > target_samples:
        y = y[:target_samples]
    # Pad samples if # of samples is less than 3000
    elif len(y) < target_samples:
        y = np.pad(y, (0, target_samples - len(y)), mode="constant")
    return y

def compute_log_spec(y: np.ndarray, n_fft: int = 256, hop_length: int = 32) -> np.ndarray:
    S = np.abs(librosa.stft(y, n_fft=n_fft, hop_length=hop_length)) ** 2
    return librosa.power_to_db(S, ref=np.max)