import argparse
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import soundfile as sf
from scipy.signal import butter, sosfiltfilt, stft

from data import load_split_metadata

def load_clean_waveform(wav_path: Path, target_sr: int = 1000, clip_samples: int = 3000) -> np.ndarray:
    y, sr = sf.read(wav_path, dtype="float32", always_2d=False)
    if y.ndim > 1:
        y = y.mean(axis=1)
    if len(y) > clip_samples:
        y = y[:clip_samples]
    elif len(y) < clip_samples:
        y = np.pad(y, (0, clip_samples - len(y)))

    # 4th-order 42-350 Hz Butterworth bandpass filter (removes <50 Hz mooring/wave rumble)
    sos = butter(4, [42.0, 350.0], btype="bandpass", fs=target_sr, output="sos")
    return sosfiltfilt(sos, y).astype(np.float32)

def compute_power_db(y: np.ndarray, sr: int = 1000) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    freqs, times, Zxx = stft(y, fs=sr, window="hann", nperseg=256, noverlap=240)
    power_db = 10.0 * np.log10(np.abs(Zxx) ** 2 + 1e-12)
    return freqs, times, power_db

def apply_training_augmentations(
    y_clean: np.ndarray,
    noise_wav: np.ndarray,
    target_snr_db: float = -3.0,
    shift_sec: float = -0.65,
    sr: int = 1000,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Applies the three dynamic training augmentations:
      1. Circular time shift (in seconds)
      2. Same-deployment background noise mixing at target_snr_db
      3. SpecAugment frequency & time masking on the log-power spectrogram
    """
    rng = np.random.default_rng(seed)

    # Time shift
    shift_samples = int(round(shift_sec * sr))
    y_shifted = np.roll(y_clean, shift_samples)

    # Same-deployment noise mixing scaled to target SNR (measured in the 70-250 Hz call band)
    sos_call = butter(4, [70.0, 250.0], btype="bandpass", fs=sr, output="sos")
    sig_band = sosfiltfilt(sos_call, y_shifted)
    noise_band = sosfiltfilt(sos_call, noise_wav)

    sig_rms = float(np.sqrt(np.mean(sig_band ** 2)) + 1e-12)
    noise_rms = float(np.sqrt(np.mean(noise_band ** 2)) + 1e-12)
    desired_noise_rms = sig_rms / (10.0 ** (target_snr_db / 20.0))
    y_noisy = y_shifted + noise_wav * (desired_noise_rms / noise_rms)

    # Compute spectrogram before applying SpecAugment masks
    freqs, times, power_db = compute_power_db(y_noisy, sr=sr)
    aug_db = power_db.copy()
    mask_fill = float(np.median(aug_db))

    # SpecAugment: 1 narrow frequency mask (up to 400 Hz display band) + 1 short time mask
    valid_f_bins = np.where((freqs >= 55) & (freqs <= 340))[0]
    f_width = 5
    f0 = int(rng.choice(valid_f_bins[:-f_width]))
    aug_db[f0 : f0 + f_width, :] = mask_fill

    t_width = 14  # ~0.22 s mask
    t0 = int(rng.integers(10, aug_db.shape[1] - t_width - 10))
    aug_db[:, t0 : t0 + t_width] = mask_fill

    return freqs, times, aug_db

def plot_slide_spectrogram(
    data_root: Path,
    out_path: Path,
    clip_name: str | None = None,
    min_snr: float = 8.0,
    target_snr: float = -3.0,
    shift_sec: float = -0.65,
    annotate_upcall: bool = True,
    seed: int = 42,
):
    val_df = load_split_metadata(data_root, split="val")
    positives = val_df[val_df["label"] == 1].copy()
    negatives = val_df[val_df["label"] == 0].copy()

    if clip_name is not None:
        match = val_df[val_df["clip_name"] == clip_name]
        if match.empty:
            raise FileNotFoundError(f"Clip '{clip_name}' not found in validation metadata.")
        row = match.iloc[0]
    else:
        clear_calls = positives[positives["snr"] >= min_snr].sort_values("snr", ascending=False)
        row = clear_calls.iloc[0] if not clear_calls.empty else positives.sort_values("snr", ascending=False).iloc[0]

    # Pick a background noise clip from the same hydrophone deployment
    same_ds_neg = negatives[negatives["dataset"] == row["dataset"]] if "dataset" in val_df.columns else negatives
    if same_ds_neg.empty:
        same_ds_neg = negatives
    noise_row = same_ds_neg.sample(n=1, random_state=seed).iloc[0]

    sr = 1000
    y_clean = load_clean_waveform(Path(row["filepath"]), target_sr=sr)
    y_noise = load_clean_waveform(Path(noise_row["filepath"]), target_sr=sr)

    freqs, times, clean_db = compute_power_db(y_clean, sr=sr)
    _, _, aug_db = apply_training_augmentations(
        y_clean,
        y_noise,
        target_snr_db=target_snr,
        shift_sec=shift_sec,
        sr=sr,
        seed=seed,
    )

    plt.rcParams.update({
        "font.size": 12,
        "axes.titlesize": 13.5,
        "axes.labelsize": 12,
        "xtick.labelsize": 10.5,
        "ytick.labelsize": 10.5,
    })

    fig, axes = plt.subplots(1, 2, figsize=(13.5, 4.5), sharey=True, layout="constrained")

    # Left Panel: Original Bandpass-Filtered Clip
    vmax_clean = float(np.max(clean_db))
    mesh0 = axes[0].pcolormesh(
        times,
        freqs,
        clean_db,
        shading="gouraud",
        cmap="magma",
        vmin=vmax_clean - 55.0,
        vmax=vmax_clean,
    )
    axes[0].set_ylim(0, 400)
    axes[0].set_xlabel("Time (seconds)", fontweight="bold")
    axes[0].set_ylabel("Frequency (Hz)", fontweight="bold")
    axes[0].set_title(
        f"Original Upcall | {row['clip_name']} (SNR: {row['snr']:.1f} dB)",
        fontweight="bold",
        pad=10,
    )

    if annotate_upcall and int(row["label"]) == 1:
        axes[0].annotate(
            "Characteristic Upcall\n(~70-250 Hz upward sweep)",
            xy=(1.55, 165),
            xytext=(1.85, 290),
            color="white",
            fontsize=10.5,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#1a1a2e", edgecolor="#2ce6a7", lw=1.5),
            arrowprops=dict(arrowstyle="->", color="#2ce6a7", lw=2.0, connectionstyle="arc3,rad=-0.15"),
        )

    # Right Panel: Augmented Version (Shifted + Low-SNR Noise Mix + SpecAugment)
    vmax_aug = float(np.max(aug_db))
    mesh1 = axes[1].pcolormesh(
        times,
        freqs,
        aug_db,
        shading="gouraud",
        cmap="magma",
        vmin=vmax_aug - 55.0,
        vmax=vmax_aug,
    )
    axes[1].set_ylim(0, 400)
    axes[1].set_xlabel("Time (seconds)", fontweight="bold")
    axes[1].set_title(
        f"Augmented (Shift {shift_sec:+.2f}s, Mixed SNR: {target_snr:.0f} dB + SpecAugment)",
        fontweight="bold",
        pad=10,
    )

    if annotate_upcall and int(row["label"]) == 1:
        shifted_x = float(np.clip(1.55 + shift_sec, 0.25, 2.75))
        axes[1].annotate(
            "Shifted & Buried in Noise\n+ Time/Freq Masks",
            xy=(shifted_x, 165),
            xytext=(1.35, 305),
            color="white",
            fontsize=10.5,
            fontweight="bold",
            bbox=dict(boxstyle="round,pad=0.35", facecolor="#1a1a2e", edgecolor="#c2a5ff", lw=1.5),
            arrowprops=dict(arrowstyle="->", color="#c2a5ff", lw=2.0, connectionstyle="arc3,rad=-0.15"),
        )

    cbar = fig.colorbar(mesh1, ax=axes[1], pad=0.02)
    cbar.set_label("Relative Energy (dB)", fontweight="bold")

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=300)
    plt.close(fig)
    print(
        f"Saved side-by-side slide spectrogram for {row['clip_name']} "
        f"(Original SNR={row['snr']:.2f} dB, Augmented SNR={target_snr:.1f} dB) -> {out_path}"
    )

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate a side-by-side original vs. augmented NARW spectrogram.")
    parser.add_argument("--data_root", type=Path, default=Path("data/whale_dataset/dataset/clips"))
    parser.add_argument("--out", type=Path, default=Path("images/slide_upcall_augmented.png"))
    parser.add_argument("--clip", type=str, default=None, help="Optional specific clip_name (e.g., A_0012.wav)")
    parser.add_argument("--target_snr", type=float, default=-3.0, help="Target SNR (dB) for synthetic noise mixing")
    parser.add_argument("--shift_sec", type=float, default=-0.65, help="Time shift in seconds")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for noise clip & SpecAugment mask placement")
    parser.add_argument("--no_annotate", action="store_true", help="Disable the callout arrow boxes")
    args = parser.parse_args()

    plot_slide_spectrogram(
        data_root=args.data_root,
        out_path=args.out,
        clip_name=args.clip,
        target_snr=args.target_snr,
        shift_sec=args.shift_sec,
        annotate_upcall=not args.no_annotate,
        seed=args.seed,
    )