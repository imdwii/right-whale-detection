import pandas as pd
from pathlib import Path

split_types = ["train", "val"]
dataset_splits = ["A", "B", "C"]

total_train_length = 0
total_val_length = 0

for split_type in split_types:
    for dataset_split in dataset_splits:
        if split_type == "val" and dataset_split == "C":
            break

        dataset_path = Path(rf"data\whale_dataset\dataset\clips\dataset_{dataset_split}\{split_type}\annotations_{dataset_split}_{split_type}.csv")

        # Load the CSV file into a DataFrame
        df = pd.read_csv(dataset_path, sep=";")
        df_length = len(df)

        # Display the length of each dataset
        print(f"{split_type} {dataset_split} length: {df_length}")

        total_non_upcall_count = (df['label'] == 0).sum()
        total_upcall_count = (df['label'] == 1).sum()

        # Display total class counts
        print(f"Total count for non-upcalls: {total_non_upcall_count}")
        print(f"Total count for upcalls: {total_upcall_count}")

        print(f"The split percentage for upcalls and non-upcalls is: {total_non_upcall_count/df_length*100:.0f}% non-upcalls and {total_upcall_count/df_length*100:.0f}% upcalls")

        print("SNR Statistics:")
        mean = df["snr"].mean()
        median = df["snr"].median()
        iqr = df["snr"].quantile(0.75) - df["snr"].quantile(0.25)
        print(f"Mean: {mean:.2f} | Median: {median:.2f} | IQR: {iqr:.2f}\n")

        if split_type == "train":
            total_train_length += df_length
        else:
            total_val_length += df_length

print(f"Train length: {total_train_length}")
print(f"Val length: {total_val_length}")