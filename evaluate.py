import sys
from pathlib import Path

import soundfile as sf
import torch

from src.datasets.collate import collate_fn
from src.datasets.custom_dir_dataset import CustomDirDataset
from src.metrics import PESQ, SDRi, SISNRi, STOI
from src.metrics.separation_metric import calculate_metrics
from src.metrics.tracker import MetricTracker


def evaluate(dataset_dir, predictions_dir):
    """Return the number of mixtures and the mean metrics for saved outputs."""
    dataset = CustomDirDataset(dataset_dir)
    if len(dataset) == 0:
        raise ValueError(f"No mixtures in {dataset_dir / 'audio' / 'mix'}")

    metrics = [
        SISNRi(name="SI-SNRi"),
        SDRi(name="SDRi"),
        PESQ(name="PESQ", num_workers=1),
        STOI(name="STOI", num_workers=1),
    ]
    metric_tracker = MetricTracker(*(metric.name for metric in metrics))
    for item in dataset:
        filename = item["filename"]
        mixture = item["mixture"]
        sources = item["sources"]
        predictions = []
        sample_rates = {item["sample_rate"]}
        for speaker in ("s1", "s2"):
            waveform, sample_rate = sf.read(
                predictions_dir / speaker / filename, dtype="float32"
            )
            predictions.append(torch.from_numpy(waveform))
            sample_rates.add(sample_rate)

        predicted_sources = torch.stack(predictions)
        if sample_rates != {16000} or mixture.ndim != 1:
            raise ValueError(f"Expected 16 kHz mono audio for {filename}")
        if sources.shape != predicted_sources.shape or sources.shape != (
            2,
            len(mixture),
        ):
            raise ValueError(f"Track lengths do not match for {filename}")

        batch = collate_fn([item])
        batch["predicted_sources"] = predicted_sources.unsqueeze(0)

        for name, value in calculate_metrics(metrics, batch).items():
            metric_tracker.update(name, value)

    return len(dataset), metric_tracker.result()


def main():
    if len(sys.argv) != 3:
        raise SystemExit("Usage: python evaluate.py DATASET_DIR PREDICTIONS_DIR")

    dataset_dir, predictions_dir = map(Path, sys.argv[1:])
    count, scores = evaluate(dataset_dir, predictions_dir)
    print(f"Mixtures: {count}")
    for name, score in scores.items():
        print(f"{name}: {score:.4f}")


if __name__ == "__main__":
    main()
