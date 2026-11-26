"""
Read pairs from a deduplicated source pool for on-the-fly mixing.
"""

import numpy as np
import soundfile as sf
import torch

from pathlib import Path


from torch.utils.data import Dataset
from src.utils.io_utils import ROOT_PATH


class DynamicMixingDataset(Dataset):
    """
    Read pairs from a deduplicated source pool for on-the-fly mixing.
    """

    def __init__(self, split, mouths, data_dir=None, transforms=None):
        """
        Index unique utterance IDs from the s1 and s2 folders.

        Args:
            split (str): Source split, train or test.
            mouths (bool): Index the mouth archive for each utterance.
            data_dir (str | Path | None): Dataset root; None selects
                data/datasets/dla_dataset.
            transforms (Callable | None): Sample transforms, normally ending with
                MixSources and PackSources.
        """
        assert split in ["train", "test"]

        if data_dir is None:
            data_dir = ROOT_PATH / "data" / "datasets" / "dla_dataset"

        data_dir = Path(data_dir)
        assert data_dir.exists()

        self.data_dir = data_dir

        self.mouths = mouths
        self.transforms = transforms

        data = []
        audio_dir = Path(data_dir) / "audio" / split
        mouths_dir = Path(data_dir) / "mouths"

        for path in sorted(Path(audio_dir / "s1").iterdir()):
            entry_s1 = {}
            entry_s2 = {}
            if path.suffix in [".mp3", ".wav", ".flac"]:
                s1, s2 = path.stem.split("_")

                entry_s1["path"] = path

                s2_path = audio_dir / "s2" / path.name
                assert s2_path.exists()
                entry_s2["path"] = s2_path

                entry_s1["id"] = s1
                entry_s2["id"] = s2

                if mouths:
                    mouths1_path = Path(mouths_dir) / (s1 + ".npz")
                    mouths2_path = Path(mouths_dir) / (s2 + ".npz")

                    assert mouths1_path.exists() and mouths2_path.exists()

                    entry_s1["mouths_path"] = mouths1_path
                    entry_s2["mouths_path"] = mouths2_path

            if len(entry_s1) > 0:
                data.append(entry_s1)
                data.append(entry_s2)

        self.data = list({d["id"]: d for d in data}.values())

    def __len__(self):
        """
        Return the number of complete pairs in one source-pool pass.
        """
        return len(self.data) // 2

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

    def __getitem__(self, indices):
        """
        Read a source pair supplied by DynamicMixingSampler.

        Args:
            indices (tuple[int, int]): Two indices into the unique utterance pool.

        Returns:
            sample (dict): s1 and s2 waveforms (T,), metadata and optional raw mouth
                videos. Mixture creation and source stacking are performed by
                transforms.
        """
        i, j = indices

        entry1 = self.data[i]
        entry2 = self.data[j]

        wf1, sr1 = self._read_audio(entry1["path"])
        wf2, sr2 = self._read_audio(entry2["path"])

        assert sr1 == sr2

        item = {
            "s1": wf1,
            "s2": wf2,
            "filename": entry1["path"].name,
            "sample_rate": sr1,
        }

        if self.mouths:
            mouths1 = self._read_mouths(entry1["mouths_path"])
            mouths2 = self._read_mouths(entry2["mouths_path"])
            item["mouths1"] = mouths1
            item["mouths2"] = mouths2

        if self.transforms is not None:
            item = self.transforms(item)
        return item
