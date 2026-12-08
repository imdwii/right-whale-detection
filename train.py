import random
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader

from data import NARWClipDataset, load_split_metadata
from model import LogSpecPreprocessor, NARWResNet18

def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)

@torch.no_grad()
def evaluate_stratified(
    model: nn.Module,
    preprocessor: nn.Module,
    val_loader: DataLoader,
    device: torch.device,
    threshold: float = 0.5,
) -> dict:
    model.eval()
    preprocessor.eval()

    all_probs, all_labels, all_ds, all_snr = [], [], [], []
    for batch in val_loader:
        wav = batch["waveform"].to(device, non_blocking=True)
        specs = preprocessor(wav)
        logits = model(specs).squeeze(-1)
        probs = torch.sigmoid(logits).cpu().numpy()

        all_probs.append(probs)
        all_labels.append(batch["label"].numpy())
        all_ds.extend(batch["dataset"])
        all_snr.append(batch["snr"].numpy())

    res = pd.DataFrame({
        "prob": np.concatenate(all_probs),
        "label": np.concatenate(all_labels).astype(int),
        "dataset": all_ds,
        "snr": np.concatenate(all_snr),
    })

    metrics = {
        "overall_pr_auc": average_precision_score(res["label"], res["prob"]),
        "overall_roc_auc": roc_auc_score(res["label"], res["prob"]),
        "overall_f1": f1_score(res["label"], (res["prob"] >= threshold).astype(int)),
    }

    # Stratified by deployment (A, B, C)
    ds_pr_aucs = []
    for ds in ["A", "B", "C"]:
        sub = res[res["dataset"] == ds]
        if sub["label"].nunique() == 2:
            pr_auc = average_precision_score(sub["label"], sub["prob"])
            metrics[f"ds_{ds}_pr_auc"] = pr_auc
            metrics[f"ds_{ds}_f1"] = f1_score(sub["label"], (sub["prob"] >= threshold).astype(int))
            ds_pr_aucs.append(pr_auc)

    metrics["macro_ds_pr_auc"] = float(np.mean(ds_pr_aucs)) if ds_pr_aucs else metrics["overall_pr_auc"]

    # Stratified by SNR bin (positives in bin vs. all validation negatives)
    neg = res[res["label"] == 0]
    pos = res[res["label"] == 1]
    snr_bins = [
        ("lt_0dB", pos[pos["snr"] < 0]),
        ("0_to_5dB", pos[(pos["snr"] >= 0) & (pos["snr"] <= 5)]),
        ("gt_5dB", pos[pos["snr"] > 5]),
    ]
    for bin_name, pos_sub in snr_bins:
        if len(pos_sub) > 0:
            eval_df = pd.concat([pos_sub, neg], ignore_index=True)
            metrics[f"snr_{bin_name}_pr_auc"] = average_precision_score(eval_df["label"], eval_df["prob"])
            metrics[f"snr_{bin_name}_recall"] = float((pos_sub["prob"] >= threshold).mean())

    return metrics

def train_model(
    data_root: Path = Path("data/whale_dataset/dataset/clips"),
    checkpoint_dir: Path = Path("checkpoints"),
    epochs: int = 25,
    batch_size: int = 64,
    lr: float = 1e-3,
    num_workers: int = 0,
    seed: int = 42,
):
    seed_everything(seed)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on device: {device}")

    train_df = load_split_metadata(data_root, split="train")
    val_df = load_split_metadata(data_root, split="val")

    n_pos = int((train_df["label"] == 1).sum())
    n_neg = int((train_df["label"] == 0).sum())
    print(f"Train clips: {len(train_df)} (pos={n_pos}, neg={n_neg}) | Val clips: {len(val_df)}")

    train_ds = NARWClipDataset(train_df, is_train=True)
    val_ds = NARWClipDataset(val_df, is_train=False)

    train_loader = DataLoader(
        train_ds, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=batch_size, shuffle=False, num_workers=num_workers, pin_memory=True
    )

    preprocessor = LogSpecPreprocessor(n_fft=256, hop_length=32).to(device)
    model = NARWResNet18(dropout=0.3).to(device)

    pos_weight = torch.tensor([n_neg / max(n_pos, 1)], dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    best_macro_pr_auc = -1.0
    history = []

    for epoch in range(1, epochs + 1):
        model.train()
        preprocessor.train()
        running_loss = 0.0

        for batch in train_loader:
            wav = batch["waveform"].to(device, non_blocking=True)
            labels = batch["label"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            specs = preprocessor(wav)
            logits = model(specs).squeeze(-1)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * len(labels)

        scheduler.step()
        train_loss = running_loss / len(train_ds)

        val_metrics = evaluate_stratified(model, preprocessor, val_loader, device)
        val_metrics["epoch"] = epoch
        val_metrics["train_loss"] = train_loss
        history.append(val_metrics)

        ds_summary = ", ".join(
            f"{ds}={val_metrics[f'ds_{ds}_pr_auc']:.3f}"
            for ds in ["A", "B", "C"]
            if f"ds_{ds}_pr_auc" in val_metrics
        )

        print(
            f"Epoch {epoch:02d}/{epochs:02d} | Loss: {train_loss:.4f} | "
            f"Macro Val PR-AUC: {val_metrics['macro_ds_pr_auc']:.4f} ({ds_summary}) | "
            f"SNR<0dB PR-AUC: {val_metrics.get('snr_lt_0dB_pr_auc', 0):.3f}"
        )

        if val_metrics["macro_ds_pr_auc"] > best_macro_pr_auc:
            best_macro_pr_auc = val_metrics["macro_ds_pr_auc"]
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "preprocessor_state_dict": preprocessor.state_dict(),
                    "val_metrics": val_metrics,
                },
                checkpoint_dir / "best_resnet18_narw.pt",
            )

    pd.DataFrame(history).to_csv(checkpoint_dir / "training_history.csv", index=False)
    print(f"Done. Best Macro Deployment PR-AUC: {best_macro_pr_auc:.4f}")

if __name__ == "__main__":
    # Note: On Windows, if num_workers > 0 causes multiprocessing issues, set num_workers=0
    train_model(num_workers=0)