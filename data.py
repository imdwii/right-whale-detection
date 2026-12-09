from pathlib import Path
import pandas as pd
import librosa
import numpy as np
import torch
from scipy.signal import butter, sosfiltfilt
from torch.utils.data import Dataset

def load_split_metadata(base_dir: Path, split: str = "train") -> pd.DataFrame:
    frames = []
    for ds in ["A", "B", "C"]:
        split_dir = base_dir / f"dataset_{ds}" / split
        csv_path = split_dir / f"annotations_{ds}_{split}.csv"
        if not csv_path.exists():
            print(f"[Info] Skipping {ds}/{split}: {csv_path} not found.")
            continue
        df = pd.read_csv(csv_path, sep=";")
        df["dataset"] = ds
        df["filepath"] = df["clip_name"].apply(lambda f: str(split_dir / "audio" / f))
        frames.append(df)
    if not frames:
        raise FileNotFoundError(f"No annotation CSVs found for split='{split}' under {base_dir}")
    return pd.concat(frames, ignore_index=True)

class NARWClipDataset(Dataset):
    def __init__(
        self,
        df: pd.DataFrame,
        sr: int = 1000,
        target_samples: int = 3000,
        is_train: bool = True,
        max_shift_s: float = 0.65,
        noise_mix_prob: float = 0.5,
        snr_range: tuple[float, float] = (-8.0, 6.0),
        cache_in_ram: bool = True,
    ):
        self.df = df.reset_index(drop=True)
        self.sr = sr
        self.target_samples = target_samples
        self.is_train = is_train
        self.max_shift_samples = int(max_shift_s * sr)
        self.noise_mix_prob = noise_mix_prob
        self.snr_range = snr_range

        # 4th-order Butterworth bandpass (42–350 Hz) to strip low and high frequency rumble
        self.sos = butter(N=4, Wn=[42.0, 350.0], btype="bandpass", fs=sr, output="sos")

        # Index negative filepaths per deployment for same-domain noise mixing
        self.neg_pools = {
            ds: sub[sub["label"] == 0]["filepath"].tolist()
            for ds, sub in self.df.groupby("dataset")
        }

        self.cache_in_ram = cache_in_ram
        self.audio_cache: dict[str, np.ndarray] = {}
        if self.cache_in_ram:
            unique_paths = self.df["filepath"].unique()
            for p in unique_paths:
                self.audio_cache[p] = self._read_and_filter(p)

    def _read_and_filter(self, path: str) -> np.ndarray:
        """Reads from disk, enforces 3,000 samples, and applies zero-phase Butterworth bandpass."""
        y, _ = librosa.load(path, sr=self.sr, mono=True)
        if len(y) > self.target_samples:
            y = y[: self.target_samples]
        elif len(y) < self.target_samples:
            y = np.pad(y, (0, self.target_samples - len(y)))
        return sosfiltfilt(self.sos, y).astype(np.float32)

    def _load_filtered(self, path: str) -> np.ndarray:
        """Returns a fresh copy from RAM cache if enabled, otherwise reads from disk."""
        if path in self.audio_cache:
            return self.audio_cache[path].copy()
        return self._read_and_filter(path)

    def _time_shift(self, y: np.ndarray) -> np.ndarray:
        shift = np.random.randint(-self.max_shift_samples, self.max_shift_samples + 1)
        if shift == 0:
            return y
        out = np.zeros_like(y)
        if shift > 0:
            out[shift:] = y[:-shift]
        else:
            out[:shift] = y[-shift:]
        return out

    def _mix_noise_at_snr(self, signal: np.ndarray, noise: np.ndarray, target_snr_db: float) -> np.ndarray:
        # Measure RMS inside the active call window (center 1.5s) vs full noise clip
        sig_rms = np.sqrt(np.mean(signal**2)) + 1e-12
        noise_rms = np.sqrt(np.mean(noise**2)) + 1e-12
        desired_noise_rms = sig_rms / (10.0 ** (target_snr_db / 20.0))
        scaled_noise = noise * (desired_noise_rms / noise_rms)
        return signal + scaled_noise

    def __len__(self) -> int:
        return len(self.df)

    def __getitem__(self, idx: int):
        row = self.df.iloc[idx]
        y = self._load_filtered(row["filepath"])
        label = float(row["label"])
        ds = row["dataset"]
        snr = float(row["snr"]) if pd.notna(row["snr"]) else np.nan

        if self.is_train:
            y = self._time_shift(y)

            # Mix same-deployment noise into positive clips (especially clean/high-SNR ones)
            if label == 1.0 and np.random.rand() < self.noise_mix_prob:
                if pd.isna(snr) or snr > 0.0:
                    noise_path = np.random.choice(self.neg_pools[ds])
                    noise = self._load_filtered(noise_path)
                    noise = self._time_shift(noise)
                    target_snr = np.random.uniform(*self.snr_range)
                    y = self._mix_noise_at_snr(y, noise, target_snr)

        return {
            "waveform": torch.from_numpy(y),
            "label": torch.tensor(label, dtype=torch.float32),
            "dataset": ds,
            "snr": snr,
        }