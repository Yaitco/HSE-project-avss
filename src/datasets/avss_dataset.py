import numpy as np
import soundfile as sf
import torch

from pathlib import Path
from random import Random


from torch.utils.data import Dataset
from src.utils.io_utils import ROOT_PATH


class AvssDataset(Dataset):
    def __init__(
        self,
        split,
        mouths,
        data_dir=None,
        transforms=None,
        max_examples=None,
        subset_seed=67,
    ):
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
        return len(self.data)

    def _read_audio(self, path):
        samples, sample_rate = sf.read(path, dtype="float32")
        waveform = torch.from_numpy(samples)
        return waveform, sample_rate

    def _read_mouths(self, path):
        mouths = torch.from_numpy(np.load(path)["data"])
        return mouths

    def __getitem__(self, index):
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
