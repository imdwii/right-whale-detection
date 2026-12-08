from pathlib import Path
import librosa
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from utils import load_fixed_clip, compute_log_spec
from scipy.signal import welch

def plot_domain_shift_and_timing(
    audio_dir: Path,
    df: pd.DataFrame,
    sr: int = 1000,
    max_per_group: int = 300,
    seed: int = 42,
):
    df = df.copy()

    # Extract dataset letter
    df["dataset"] = df["clip_name"].str.split("_").str[0]
    dataset_letter = df["dataset"].iloc[0]

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5))

    # Plot mean power spectral density (PSD) of non-upcalls across A, B, C
    ax_psd = axes[0]
    neg_all = df[df["label"] == 0]
    sub = neg_all.sample(min(max_per_group, len(neg_all)), random_state=seed)
    psds = []
    freqs = None
    for fname in sub["clip_name"]:
        y = load_fixed_clip(audio_dir / fname, target_sr=sr, target_samples=3000)
        freqs, pxx = welch(y, fs=sr, nperseg=256)
        psds.append(10 * np.log10(pxx + 1e-12))

    mean_psd = np.mean(psds, axis=0)
    std_psd = np.std(psds, axis=0)
    ax_psd.plot(freqs, mean_psd, label=f"Dataset {dataset_letter} (n={len(psds)})", linewidth=2)
    ax_psd.fill_between(freqs, mean_psd - std_psd, mean_psd + std_psd, alpha=0.15)

    ax_psd.axvspan(50, 250, color="gray", alpha=0.15, label="NARW Upcall Band (50-250 Hz)")
    ax_psd.set_title("Background Noise PSD by Deployment (label = 0)")
    ax_psd.set_xlabel("Frequency (Hz)")
    ax_psd.set_ylabel("Power Spectral Density (dB/Hz)")
    ax_psd.set_xlim(0, 500)
    ax_psd.grid(True, alpha=0.3)
    ax_psd.legend()

    # Plot peak energy timing offset in whale upcalls
    ax_time = axes[1]
    pos_all = df[df["label"] == 1]
    pos_df = pos_all.sample(min(max_per_group * 3, len(pos_all)), random_state=seed)
    peak_times = []

    freqs_stft = librosa.fft_frequencies(sr=sr, n_fft=256)
    band_mask = (freqs_stft >= 50) & (freqs_stft <= 250)

    for fname in pos_df["clip_name"]:
        y = load_fixed_clip(audio_dir / fname, target_sr=sr, target_samples=3000)
        S = np.abs(librosa.stft(y, n_fft=256, hop_length=32)) ** 2
        band_energy = S[band_mask, :].mean(axis=0)
        peak_frame = int(np.argmax(band_energy))
        peak_times.append(librosa.frames_to_time(peak_frame, sr=sr, hop_length=32))

    ax_time.hist(peak_times, bins=24, range=(0, 3.0), color="steelblue", edgecolor="black", alpha=0.8)
    ax_time.axvline(1.5, color="crimson", linestyle="--", label="Clip Center (1.5 s)")
    ax_time.set_title("Peak 50-250 Hz Energy Timing in Positive Clips")
    ax_time.set_xlabel("Time Within 3s Clip (s)")
    ax_time.set_ylabel("Clip Count")
    ax_time.set_xlim(0, 3.0)
    ax_time.grid(True, alpha=0.3)
    ax_time.legend()

    plt.tight_layout()
    plt.savefig(f"images/eda_domain_shift_timing_dataset_{dataset_letter}.png", dpi=150)

def plot_clip_spectrogram_grid(audio_dir: Path, df: pd.DataFrame, sr: int = 1000, seed: int = 42,):
    # Extract dataset letter
    dataset_letter = df["clip_name"].str.split("_").str[0].iloc[0]

    pos = df[df["label"] == 1].dropna(subset=["snr"])
    high_snr = pos.sort_values("snr", ascending=False).head(4)
    low_snr = pos.sort_values("snr", ascending=True).head(4)

    # Rank non-upcalls by energy in the 50–250 Hz upcall band to distinguish between definitive non-upcalls
    neg_all = df[df["label"] == 0]
    neg = neg_all.sample(min(400, len(neg_all)), random_state=seed).copy()
    freqs = librosa.fft_frequencies(sr=sr, n_fft=256)
    band_mask = (freqs >= 50) & (freqs <= 250)

    band_energies = []
    for fname in neg["clip_name"]:
        y = load_fixed_clip(audio_dir / fname, target_sr=sr, target_samples=3000)
        S = np.abs(librosa.stft(y, n_fft=256, hop_length=32)) ** 2
        band_energies.append(float(S[band_mask, :].mean()))
    neg["band_energy"] = band_energies
    hard_neg = neg.sort_values("band_energy", ascending=False).head(4)

    rows = [
        ("High-SNR Pos", high_snr),
        ("Low-SNR Pos", low_snr),
        ("Hard Neg (50-250 Hz)", hard_neg),
    ]

    fig, axes = plt.subplots(3, 4, figsize=(15, 9), sharex=True, sharey=True)
    for r_idx, (row_label, subset) in enumerate(rows):
        for c_idx, (_, row) in enumerate(subset.iterrows()):
            ax = axes[r_idx, c_idx]
            y = load_fixed_clip(audio_dir / row["clip_name"], target_sr=sr, target_samples=3000)
            S_db = compute_log_spec(y)

            img = librosa.display.specshow(
                S_db,
                sr=sr,
                hop_length=32,
                x_axis="time",
                y_axis="linear",
                ax=ax,
                cmap="magma",
                vmin=-60,
                vmax=0,
            )
            ax.axhline(50, color="cyan", linestyle=":", linewidth=0.8)
            ax.axhline(250, color="cyan", linestyle=":", linewidth=0.8)
            snr_str = f"{row['snr']:.1f} dB" if pd.notna(row["snr"]) else "N/A"
            ax.set_title(f"{row['clip_name']} | SNR: {snr_str}", fontsize=9)
            if c_idx == 0:
                ax.set_ylabel(f"{row_label}\nFreq (Hz)")
            else:
                ax.set_ylabel("")
            if r_idx < 2:
                ax.set_xlabel("")

    plt.tight_layout()
    fig.colorbar(img, ax=axes.ravel().tolist(), shrink=0.6, label="Power (dB)")
    plt.suptitle("NARW Upcall Spectrogram Inspection Grid (Linear 0-500 Hz)", fontsize=13, y=1.01)
    plt.savefig(f"images/eda_spectrogram_grid_dataset_{dataset_letter}.png", dpi=150, bbox_inches="tight")

dataset_splits = ["A", "B", "C"]

for dataset_split in dataset_splits:
    dataset_path = Path(rf"data\whale_dataset\dataset\clips\dataset_{dataset_split}\train\annotations_{dataset_split}_train.csv")
    audio_clip_path = Path(rf"data\whale_dataset\dataset\clips\dataset_{dataset_split}\train\audio")

    # Load the CSV file into a DataFrame
    df = pd.read_csv(dataset_path, sep=";")

    plot_domain_shift_and_timing(audio_clip_path, df)
    plot_clip_spectrogram_grid(audio_clip_path, df)
plt.show()