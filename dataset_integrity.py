import librosa
import pandas as pd
from pathlib import Path

split_types = ["train", "val"]
dataset_splits = ["A", "B", "C"]
sample_count = []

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

        y, sr = librosa.load(audio_clip_path, sr=1000, mono=False)

        # Check if there are 3000 samples in each clip
        sample_count.append(y.shape[-1] == 3000)

        if y.shape[-1] != 3000:
            print(f"Audio clip: {clip_name} | Sample count: {y.shape[-1]}")

print(f"Total clips with more/less than 3000 samples: {sample_count.count(False)}")