from pathlib import Path
from types import SimpleNamespace
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from sklearn.metrics import average_precision_score, precision_recall_curve, confusion_matrix, ConfusionMatrixDisplay
from torch.utils.data import DataLoader

from data import NARWClipDataset, load_split_metadata
from model import LogSpecPreprocessor, build_model

PROBABILITY_THRESHOLD = 0.75

@torch.no_grad()
def get_preds(ckpt_path: Path, val_df: pd.DataFrame, device: torch.device) -> pd.DataFrame:
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg_dict = dict(ckpt.get("config", {}))

    # Resolve model architecture from 'model_arch', 'model', or checkpoint filename
    arch = cfg_dict.get("model_arch") or cfg_dict.get("model")
    if arch is None:
        stem = ckpt_path.stem.lower()
        for candidate in ("crnn", "cnn2d", "ast", "resnet18"):
            if candidate in stem:
                arch = candidate
                break
        else:
            arch = "resnet18"
    cfg_dict["model_arch"] = arch
    cfg = SimpleNamespace(**cfg_dict)

    pre = LogSpecPreprocessor(
        n_fft=256,
        hop_length=getattr(cfg, "hop_length", 32),
        freq_mask_param=getattr(cfg, "freq_mask_param", 10),
        time_mask_param=getattr(cfg, "time_mask_param", 12),
        use_frame_median=getattr(cfg, "use_frame_median", True),
    ).to(device)
    pre.load_state_dict(ckpt["preprocessor_state_dict"])
    pre.eval()

    model = build_model(cfg).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()

    ds = NARWClipDataset(val_df, is_train=False, cache_in_ram=True)
    loader = DataLoader(ds, batch_size=64, shuffle=False, num_workers=0)

    probs = []
    for batch in loader:
        wav = batch["waveform"].to(device)
        probs.append(torch.sigmoid(model(pre(wav)).squeeze(-1)).cpu().numpy())

    out = val_df.copy().reset_index(drop=True)
    out["prob"] = np.concatenate(probs)
    return out

def generate_report_plots(models: dict[str, Path], data_root: Path, out_dir: Path = Path("images")):
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    val_df = load_split_metadata(data_root, split="val")

    preds_by_model = {name: get_preds(path, val_df, device) for name, path in models.items()}

    # Overall PR Curve + SNR-Stratified PR Curves
    fig, axes = plt.subplots(1, 2, figsize=(13, 5.2), layout="constrained")

    # Left: Overall PR comparison
    for name, df in preds_by_model.items():
        prec, rec, thresh = precision_recall_curve(df["label"], df["prob"])
        ap = average_precision_score(df["label"], df["prob"])
        axes[0].plot(rec, prec, linewidth=2, label=f"{name} (PR-AUC = {ap:.3f})")

        # Mark p = 0.5 operating point
        idx_05 = np.argmin(np.abs(thresh - 0.5))
        axes[0].scatter(rec[idx_05], prec[idx_05], s=55, zorder=5)

    axes[0].set_title("Overall Validation Precision-Recall (Datasets A & B)", fontweight="bold")
    axes[0].set_xlabel("Recall (Sensitivity)")
    axes[0].set_ylabel("Precision")
    axes[0].set_xlim(0, 1.02)
    axes[0].set_ylim(0, 1.02)
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(loc="lower left")

    # Right: Stratified PR by SNR bin for each model
    snr_bins = [
        ("SNR < 0 dB", lambda d: d["snr"] < 0),
        ("0-5 dB", lambda d: (d["snr"] >= 0) & (d["snr"] <= 5)),
        ("SNR > 5 dB", lambda d: d["snr"] > 5),
    ]
    linestyles = ["-", "--", ":"]
    for m_idx, (name, df) in enumerate(preds_by_model.items()):
        neg = df[df["label"] == 0]
        pos = df[df["label"] == 1]
        for b_idx, (bin_label, cond) in enumerate(snr_bins):
            sub_df = pd.concat([pos[cond(pos)], neg], ignore_index=True)
            prec, rec, _ = precision_recall_curve(sub_df["label"], sub_df["prob"])
            ap = average_precision_score(sub_df["label"], sub_df["prob"])
            axes[1].plot(
                rec,
                prec,
                linestyle=linestyles[m_idx % len(linestyles)],
                linewidth=1.8,
                label=f"{name} | {bin_label} (AP={ap:.3f})",
            )

    axes[1].set_title("Precision-Recall Stratified by Call SNR", fontweight="bold")
    axes[1].set_xlabel("Recall (Sensitivity)")
    axes[1].set_ylabel("Precision")
    axes[1].set_xlim(0, 1.02)
    axes[1].set_ylim(0, 1.02)
    axes[1].grid(True, alpha=0.3)
    axes[1].legend(loc="lower left", fontsize=8.5)

    fig.savefig(out_dir / "pr_curves_comparison.png", dpi=200)
    plt.close(fig)

    # Detection Recall vs. SNR Curve
    fig, ax = plt.subplots(figsize=(7.5, 4.8), layout="constrained")
    edges = [-12, -3, 0, 3, 6, 15]
    centers = [-7.5, -1.5, 1.5, 4.5, 10.5]
    tick_labels = ["<-3 dB", "-3 to 0", "0 to 3", "3 to 6", ">6 dB"]

    for name, df in preds_by_model.items():
        pos = df[(df["label"] == 1) & df["snr"].notna()].copy()
        pos["bin"] = pd.cut(pos["snr"], bins=edges, labels=centers)
        recalls, counts = [], []
        for c in centers:
            sub = pos[pos["bin"] == c]
            recalls.append((sub["prob"] >= PROBABILITY_THRESHOLD).mean() if len(sub) > 0 else np.nan)
            counts.append(len(sub))
        ax.plot(range(len(centers)), recalls, marker="o", linewidth=2, label=name)

    ax.set_xticks(range(len(centers)))
    ax.set_xticklabels([f"{lbl}\n(n={n})" for lbl, n in zip(tick_labels, counts)])
    ax.set_ylim(0, 1.05)
    ax.set_ylabel(f"Detection Recall at p ≥ {PROBABILITY_THRESHOLD}")
    ax.set_xlabel("Received Signal-to-Noise Ratio (SNR)")
    ax.set_title("Upcall Detection Sensitivity Across SNR Regimes", fontweight="bold")
    ax.grid(True, alpha=0.3)
    ax.legend()

    fig.savefig(out_dir / "recall_vs_snr.png", dpi=200)
    plt.close(fig)

    # Normalized Confusion Matrices at p = 0.5
    fig, axes = plt.subplots(1, len(preds_by_model), figsize=(5.2 * len(preds_by_model), 4.5), layout="constrained")
    if len(preds_by_model) == 1:
        axes = [axes]
    for ax, (name, df) in zip(axes, preds_by_model.items()):
        cm = confusion_matrix(df["label"], (df["prob"] >= PROBABILITY_THRESHOLD).astype(int), normalize="true")
        disp = ConfusionMatrixDisplay(cm, display_labels=["Background (0)", "Upcall (1)"])
        disp.plot(ax=ax, cmap="Blues", values_format=".2%", colorbar=False)
        ax.set_title(f"{name} (Threshold = {PROBABILITY_THRESHOLD})", fontweight="bold")

    fig.savefig(out_dir / "confusion_matrices.png", dpi=200)
    plt.close(fig)
    print(f"Saved report figures to {out_dir}/")

if __name__ == "__main__":
    generate_report_plots(
        models={
            "CNN2D": Path(r"checkpoints/best_cnn2d_fdiicmu1.pt"),
            "CRNN": Path(r"checkpoints/best_crnn_g5e37224.pt"),
        },
        data_root=Path("data/whale_dataset/dataset/clips"),
    )
