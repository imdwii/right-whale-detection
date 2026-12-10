import random
import wandb
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from torch.utils.data import DataLoader

from data import NARWClipDataset, load_split_metadata
from model import LogSpecPreprocessor, NARWResNet18, CNN2D, CRNN

DEFAULT_CONFIG = {
    # Model selection
    "model": "crnn",

    "epochs": 20,
    "batch_size": 32,
    "lr": 1e-3,
    "weight_decay": 1e-4,

    "n_fft": 256,
    "dropout": 0.3,
    "hop_length": 32,
    "max_shift_s": 0.65,
    "noise_mix_prob": 0.65,
    "snr_min": -9.0,
    "snr_max": 4.0,
    "freq_mask_param": 10,
    "time_mask_param": 12,
    "use_frame_median": True,

    # CNN architecture
    "in_channels": 1,
    "conv_channels": [16, 32, 64],
    "kernel_size": 3,
    "pool_size": 2,
    "adaptive_pool_size": 4,
    "hidden_dim": 128,
    "dropout": 0.3,
    "use_batch_norm": True,

    # CRNN parameters
    "freq_pool_size": 4,
    "gru_hidden_size": 64,
    "gru_layers": 1,
    "bidirectional": True,

     # Spectrogram parameters
    "n_fft": 256,
    "hop_length": 32,
    "freq_mask_param": 10,
    "time_mask_param": 12,
    "use_frame_median": True,
}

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

    # Split validation predictions into negative (non-whale) and positive (upcall) subsets
    neg = res[res["label"] == 0]
    pos = res[res["label"] == 1]

    # Separate hard-negative evaluation on loud non-whale transients
    hard_neg = neg[neg["snr"] > 10.0]
    if len(hard_neg) > 0:
        metrics["hard_neg_gt_10dB_fpr"] = float((hard_neg["prob"] >= threshold).mean())
        metrics["hard_neg_gt_10dB_mean_prob"] = float(hard_neg["prob"].mean())
        
    # Stratified by SNR bin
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
    num_workers: int = 0,
    seed: int = 42,
):
    run = wandb.init(
    project="right-whale-detection",
    config=DEFAULT_CONFIG
)

    cfg = wandb.config

    seed_everything(seed)
    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Training on device: {device}")

    train_df = load_split_metadata(data_root, split="train")
    val_df = load_split_metadata(data_root, split="val")

    n_pos = int((train_df["label"] == 1).sum())
    n_neg = int((train_df["label"] == 0).sum())
    print(f"Train clips: {len(train_df)} (pos={n_pos}, neg={n_neg}) | Val clips: {len(val_df)}")

    train_ds = NARWClipDataset(
        train_df,
        is_train=True,
        max_shift_s=cfg.max_shift_s,
        noise_mix_prob=cfg.noise_mix_prob,
        snr_range=(cfg.snr_min, cfg.snr_max),
    )
    val_ds = NARWClipDataset(val_df, is_train=False)

    train_loader = DataLoader(
        train_ds, batch_size=cfg.batch_size, shuffle=True, num_workers=num_workers, pin_memory=True
    )
    val_loader = DataLoader(
        val_ds, batch_size=cfg.batch_size, shuffle=False, num_workers=num_workers, pin_memory=True
    )

    preprocessor = LogSpecPreprocessor(
        n_fft=cfg.n_fft, 
        hop_length=cfg.hop_length,
        freq_mask_param=cfg.freq_mask_param,
        time_mask_param=cfg.time_mask_param,
        use_frame_median=cfg.use_frame_median,
    ).to(device)
    if cfg.model == "cnn2d":

        model = CNN2D(
        in_channels=cfg.in_channels,
        conv_channels=cfg.conv_channels,
        kernel_size=cfg.kernel_size,
        pool_size=cfg.pool_size,
        adaptive_pool_size=cfg.adaptive_pool_size,
        hidden_dim=cfg.hidden_dim,
        dropout=cfg.dropout,
        use_batch_norm=cfg.use_batch_norm,
    ).to(device)

    elif cfg.model == "crnn":
        model = CRNN(
        in_channels=cfg.in_channels,
        conv_channels=cfg.conv_channels,
        kernel_size=cfg.kernel_size,
        freq_pool_size=cfg.freq_pool_size,
        gru_hidden_size=cfg.gru_hidden_size,
        gru_layers=cfg.gru_layers,
        bidirectional=cfg.bidirectional,
        dropout=cfg.dropout,
        use_batch_norm=cfg.use_batch_norm,
    ).to(device)

    elif cfg.model == "resnet18":
          model = NARWResNet18(
        dropout=cfg.dropout
    ).to(device)

    else:
        raise ValueError(f"Unknown model: {cfg.model}")

    

    pos_weight = torch.tensor([n_neg / max(n_pos, 1)], dtype=torch.float32, device=device)
    criterion = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=cfg.epochs)

    best_sweep_score = -1.0

    for epoch in range(1, cfg.epochs + 1):
        model.train()
        preprocessor.train()
        running_loss = 0.0

        for batch_idx, batch in enumerate(train_loader):
            wav = batch["waveform"].to(device, non_blocking=True)
            labels = batch["label"].to(device, non_blocking=True)

            optimizer.zero_grad(set_to_none=True)
            specs = preprocessor(wav)
            logits = model(specs).squeeze(-1)
            loss = criterion(logits, labels)
            loss.backward()
            optimizer.step()

            running_loss += loss.item() * len(labels)
            
            if (batch_idx + 1) % 100 == 0:
                print(
                    f"Epoch [{epoch}/{cfg.epochs}] | "
                    f"Batch [{batch_idx + 1}/{len(train_loader)}] | "
                    f"Loss: {loss.item():.4f}"
                )

        scheduler.step()
        train_loss = running_loss / len(train_ds)

        val_metrics = evaluate_stratified(model, preprocessor, val_loader, device)
        lt_0db = val_metrics.get("snr_lt_0dB_pr_auc", 0.0)
        sweep_score = 0.7 * val_metrics["macro_ds_pr_auc"] + 0.3 * lt_0db

        log_payload = {
            "epoch": epoch,
            "train_loss": train_loss,
            "lr": scheduler.get_last_lr()[0],
            "sweep_score": sweep_score,
            **val_metrics,
        }
        wandb.log(log_payload, step=epoch)

        if sweep_score > best_sweep_score:
            best_sweep_score = sweep_score
            wandb.run.summary["best_sweep_score"] = best_sweep_score
            wandb.run.summary["best_macro_ds_pr_auc"] = val_metrics["macro_ds_pr_auc"]
            wandb.run.summary["best_snr_lt_0dB_pr_auc"] = lt_0db
            torch.save(
                {
                    "epoch": epoch,
                    "config": dict(cfg),
                    "model_state_dict": model.state_dict(),
                    "preprocessor_state_dict": preprocessor.state_dict(),
                    "val_metrics": val_metrics,
                },
                    checkpoint_dir / f"best_{cfg.model}_{run.id}.pt"            )
        

    wandb.finish()

if __name__ == "__main__":
    # Note: On Windows, if num_workers > 0 causes multiprocessing issues, set num_workers=0
    train_model(num_workers=0)
