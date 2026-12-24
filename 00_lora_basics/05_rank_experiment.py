import csv
import importlib
from pathlib import Path

experiment = importlib.import_module("04_train_lora").experiment

if __name__ == "__main__":
    path = Path(__file__).with_name("rank_results.csv")
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["rank", "trainable", "test_mse"])
        for r in [1, 2, 4, 8, 16]:
            row = experiment(rank=r, verbose=False)
            print(row)
            writer.writerow(row)

