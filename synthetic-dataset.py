from pathlib import Path

import soundfile as sf
import torch
from tqdm import tqdm

from src.datasets.avss_dataset import AvssDataset
from src.transforms import MixSources
from src.transforms.audio_augs.polarity_inversion import PolarityInversion


def main(output_dir=None, seed: int = 42):
    root = Path(__file__).resolve().parent / "data/datasets/dla_dataset/audio"
    output_dir = root / "polarity_val" if output_dir is None else Path(output_dir)
    torch.manual_seed(seed)
    transforms = torch.nn.Sequential(PolarityInversion(p=0.5), MixSources())
    dataset = AvssDataset(
        "val", mouths=False, data_dir=root.parent, transforms=transforms
    )
    dataset.data.sort(key=lambda entry: entry["mix_path"].name)

    output_dir.mkdir(parents=True)
    for name in ("s1", "s2", "mix"):
        (output_dir / name).mkdir()

    for sample in tqdm(dataset, desc="Polarity validation"):
        sample_rate = sample["sample_rate"]
        for name in ("s1", "s2"):
            augmented = sample[name].numpy()
            sf.write(
                output_dir / name / sample["filename"],
                augmented,
                sample_rate,
                subtype="FLOAT",
            )

        mixture = sample["mixture"].numpy()
        sf.write(
            output_dir / "mix" / sample["filename"],
            mixture,
            sample_rate,
            subtype="FLOAT",
        )


if __name__ == "__main__":
    main()
