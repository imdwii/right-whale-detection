import librosa
import numpy as np
import pandas as pd
from pathlib import Path

split_types = ["train", "val"]
dataset_splits = ["A", "B", "C"]
sample_count = []
has_nan_inf_count = []
std_val_count = []
dc_offset_count = []
peak_amp_count = []

for split_type in split_types:
    for dataset_split in dataset_splits:
        if split_type == "val" and dataset_split == "C":
            break

        dataset_path = Path(rf"data\whale_dataset\dataset\clips\dataset_{dataset_split}\{split_type}\annotations_{dataset_split}_{split_type}.csv")

        # Load the CSV file into a DataFrame
        df = pd.read_csv(dataset_path, sep=";")
        df_length = len(df)

        # Display the length of each dataset
        for clip in range(0, df_length):
            clip_name = df["clip_name"].iloc[clip]

        audio_clip_path = Path(rf"data\whale_dataset\dataset\clips\dataset_{dataset_split}\{split_type}\audio\{clip_name}")

        y, sr = librosa.load(audio_clip_path, sr=None, mono=False)

        # Check if there are 3000 samples in each clip
        sample_count.append(y.shape[-1] == 3000)

        if y.shape[-1] != 3000:
            print(f"Audio clip: {clip_name} | Sample count: {y.shape[-1]}")

        has_nan_inf = not np.isfinite(y).all()
        std_val = float(np.std(y))
        dc_offset = float(np.mean(y))
        peak_amp = float(np.max(np.abs(y))) if y.shape[-1] > 0 else 0.0

        has_nan_inf_count.append(has_nan_inf)
        std_val_count.append(std_val < 1e-7)
        dc_offset_count.append(abs(dc_offset) > 0.05)
        peak_amp_count.append(peak_amp >= 0.99)

print(f"Total clips with more/less than 3000 samples: {sample_count.count(False)}")
print(f"Total clips with nans or infs: {sum(has_nan_inf_count)}")
print(f"Total clips with std = 0: {sum(std_val_count)}")
print(f"Total clips with DC offset > 0: {sum(dc_offset_count)}")
print(f"Total clips with peak amplitude > 1: {sum(peak_amp_count)}")