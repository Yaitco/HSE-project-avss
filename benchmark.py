import sys
from pathlib import Path
from statistics import mean, median
from time import perf_counter

import torch
from hydra.utils import instantiate
from omegaconf import OmegaConf

from src.datasets.collate import collate_fn
from src.utils.model_complexity import count_flops


def benchmark(config_path, dataset_dir, checkpoint_path, repeats):
    """Load a checkpoint and time repeated forwards on one mixture."""
    device = torch.device("cuda")
    config = OmegaConf.load(config_path)
    config.bundle_dir = str(config_path.resolve().parent.parent)
    config.data_dir = str(dataset_dir.resolve())
    sample = instantiate(config.datasets.custom)[0]
    if sample["sample_rate"] != 16000 or sample["mixture"].shape != (32000,):
        raise ValueError("Expected a two-second mono mixture at 16 kHz")
    batch = collate_fn([sample])
    model_inputs = {
        name: batch[name].to(device)
        for name in ("mixture", "mouths1", "mouths2")
        if name in batch
    }

    model = instantiate(config.model)
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
    model.load_state_dict(checkpoint.get("state_dict", checkpoint), strict=True)
    del checkpoint
    model = model.to(device).eval()

    flops = count_flops(model, model_inputs)

    inference_times = []
    with torch.inference_mode():
        for _ in range(5):
            model(**model_inputs)
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
        for _ in range(repeats):
            start = perf_counter()
            model(**model_inputs)
            torch.cuda.synchronize(device)
            inference_times.append((perf_counter() - start) * 1000)

    print(f"GPU: {torch.cuda.get_device_name(device)}")
    print(f"Mixture: {sample['filename']}")
    print(f"Forward latency, mean (ms): {mean(inference_times):.3f}")
    print(f"Forward latency, median (ms): {median(inference_times):.3f}")
    peak_memory = torch.cuda.max_memory_allocated(device) / 2**20
    print(f"Peak allocated GPU memory (MiB): {peak_memory:.2f}")
    print(f"Parameters: {sum(p.numel() for p in model.parameters())}")
    print(f"Checkpoint on disk (MiB): {checkpoint_path.stat().st_size / 2**20:.2f}")
    print(f"Counted FLOPs: {flops}")


def main():
    args = sys.argv[1:]
    if not 2 <= len(args) <= 4:
        raise SystemExit(
            "Usage: python benchmark.py CONFIG DATASET_DIR [REPEATS] [CHECKPOINT]"
        )

    config_path, dataset_dir = map(Path, args[:2])
    repeats = int(args[2]) if len(args) > 2 else 30
    checkpoint = Path(args[3]) if len(args) > 3 else config_path.with_name("model.pth")
    if repeats < 1:
        raise SystemExit("REPEATS must be positive")

    benchmark(config_path, dataset_dir, checkpoint, repeats)


if __name__ == "__main__":
    main()
