"""
Read aligned mixtures, reference sources and optional mouth videos from one split.
"""

import numpy as np
import soundfile as sf
import torch

from pathlib import Path
from random import Random


from torch.utils.data import Dataset
from src.utils.io_utils import ROOT_PATH


class AvssDataset(Dataset):
    """
    Read aligned mixtures, reference sources and optional mouth videos from one split.
    """

    def __init__(
        self,
        split,
        mouths,
        data_dir=None,
        transforms=None,
        max_examples=None,
        subset_seed=67,
    ):
        """
        Index audio triplets and optional videos, with an optional reproducible subset.

        Args:
            split (str): Dataset split under audio/, including synthetic_val and
                polarity_val.
            mouths (bool): Load mouths/<speaker_id>.npz for both sources.
            data_dir (str | Path | None): Dataset root; None selects
                data/datasets/dla_dataset.
            transforms (Callable | None): Transform the complete sample dictionary after
                loading.
            max_examples (int | None): Maximum subset size; None keeps the complete
                split.
            subset_seed (int): Local random seed used to select the subset.
        """
        assert split in ["train", "test", "val", "synthetic_val", "polarity_val"]

        if data_dir is None:
            data_dir = ROOT_PATH / "data" / "datasets" / "dla_dataset"

        data_dir = Path(data_dir)
        assert data_dir.exists()

        self.data_dir = data_dir

        self.mouths = mouths
        self.transforms = transforms

        data = []
        audio_dir = Path(data_dir) / "audio" / split
        assert audio_dir.exists()

        mix_dir = audio_dir / "mix"
        mouths_dir = Path(data_dir) / "mouths"

        for path in Path(mix_dir).iterdir():
            entry = {}
            if path.suffix in [".mp3", ".wav", ".flac"]:
                entry["mix_path"] = path
                name = path.name

                s1_path = Path(audio_dir) / "s1" / name
                s2_path = Path(audio_dir) / "s2" / name

                assert s1_path.exists() and s2_path.exists()

                entry["s1_path"] = s1_path
                entry["s2_path"] = s2_path

                if mouths:
                    s1, s2 = path.stem.split("_")
                    mouths1_path = Path(mouths_dir) / (s1 + ".npz")
                    mouths2_path = Path(mouths_dir) / (s2 + ".npz")

                    assert mouths1_path.exists() and mouths2_path.exists()

                    entry["mouths1_path"] = mouths1_path
                    entry["mouths2_path"] = mouths2_path

            if len(entry) > 0:
                data.append(entry)

        if max_examples is not None and max_examples < len(data):
            data.sort(key=lambda item: item["mix_path"].name)
            data = Random(subset_seed).sample(data, max_examples)

        self.data = data

    def __len__(self):
        """
        Return the number of indexed mixtures.
        """
        return len(self.data)

    def _read_audio(self, path):
        """
        Read an audio file without resampling.

        Args:
            path (str | Path): Input audio file.

        Returns:
            waveform (Tensor): Float32 samples with the file channel layout.
            sample_rate (int): Sample rate reported by the file.
        """
        samples, sample_rate = sf.read(path, dtype="float32")
        waveform = torch.from_numpy(samples)
        return waveform, sample_rate

    def _read_mouths(self, path):
        """
        Read mouth crops from the data array in an NPZ file.

        Args:
            path (str | Path): Mouth-video archive.

        Returns:
            mouths (Tensor): Unprocessed frames, normally uint8 with shape (F, H, W).
        """
        mouths = torch.from_numpy(np.load(path)["data"])
        return mouths

    def __getitem__(self, index):
        """
        Load an aligned mixture and its sources, then apply sample transforms.

        Args:
            index (int): Mixture index.

        Returns:
            sample (dict): Raw mixture, s1 and s2 waveforms (T,), filename and
                sample_rate;
                mouths1/mouths2 are included when enabled. Transforms may replace s1/s2
                with sources of shape (2, T).
        """
        data = self.data[index]

        wf_mix, sample_rate = self._read_audio(data["mix_path"])
        wf1, sr1 = self._read_audio(data["s1_path"])
        wf2, sr2 = self._read_audio(data["s2_path"])

        assert sample_rate == sr1 == sr2

        item = {
            "mixture": wf_mix,
            "s1": wf1,
            "s2": wf2,
            "filename": data["mix_path"].name,
            "sample_rate": sample_rate,
        }

        if self.mouths:
            mouths1 = self._read_mouths(data["mouths1_path"])
            mouths2 = self._read_mouths(data["mouths2_path"])
            item["mouths1"] = mouths1
            item["mouths2"] = mouths2

        if self.transforms is not None:
            item = self.transforms(item)
        return item
