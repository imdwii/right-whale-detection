from pathlib import Path
import matplotlib.pyplot as plt
from torch.utils.data import DataLoader

from data import NARWClipDataset, load_split_metadata
from model import LogSpecPreprocessor

def run_sanity_check():
    data_root = Path("data/whale_dataset/dataset/clips")
    out_dir = Path("images")
    out_dir.mkdir(parents=True, exist_ok=True)

    train_df = load_split_metadata(data_root, split="train")
    pos_only_df = train_df[train_df["label"] == 1].head(16).copy()

    # Pass full train_df to initialize neg_pools, then swap self.df to 4 positive clips
    ds = NARWClipDataset(train_df, is_train=True, noise_mix_prob=0.35)
    ds.df = pos_only_df.reset_index(drop=True)

    loader = DataLoader(ds, batch_size=4, shuffle=False)
    batch = next(iter(loader))

    preprocessor = LogSpecPreprocessor(n_fft=256, hop_length=32)
    preprocessor.train()  # Enable SpecAugment masks
    specs = preprocessor(batch["waveform"])

    print("Waveform batch shape:", batch["waveform"].shape)   # Expected: (4, 3000)
    print("Spectrogram batch shape:", specs.shape)            # Expected: (4, 1, 129, 94)

    fig, axes = plt.subplots(1, 4, figsize=(15, 3.8), layout="constrained")
    for i in range(4):
        img = specs[i, 0].numpy()
        axes[i].imshow(img, aspect="auto", origin="lower", cmap="magma", vmin=-2.0, vmax=3.0)
        axes[i].set_title(f"Dataset {batch['dataset'][i]} | Orig SNR: {batch['snr'][i]:.1f} dB")
        axes[i].set_xlabel("Time Frame (32 ms)")
        if i == 0:
            axes[i].set_ylabel("Freq Bin (0-500 Hz)")

    fig.savefig(out_dir / "augmented_input_sanity_check.png", dpi=150)
    plt.close(fig)
    print("Saved images/augmented_input_sanity_check.png")

if __name__ == "__main__":
    run_sanity_check()