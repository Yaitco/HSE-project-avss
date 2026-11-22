"""Cached Libri2Mix dev audio with deterministic, aligned validation crops."""

import json
import logging
import math
import zipfile
from pathlib import Path
from tempfile import TemporaryDirectory

import soundfile as sf
import torch
from filelock import FileLock
from torch.utils.data import Dataset

from src.utils.io_utils import ROOT_PATH


class LibriMixDataset(Dataset):
    """Load clean two-speaker dev mixtures; return the project's raw sample format.

    The default HF archive contains 16 kHz/min/dev only (about 1.25 GB compressed).
    Download/extraction runs once in __init__, before DataLoader workers start.
    Each item is a shared center crop, resampled if needed and right-padded
    to duration * sample_rate. No per-source gain normalization is applied.
    This is a cropped evaluation protocol, not full-utterance LibriMix scoring.
    """

    def __init__(
        self,
        data_dir=None,
        duration: float = 2.0,
        sample_rate: int = 16000,
        transforms=None,
        download: bool = True,
        repo_id: str = "AudioJoe/Libri2Mix",
        revision: str = "b082e8519a758e17bbe5b1c5bf523094478e0872",
    ):
        if not math.isfinite(duration) or duration <= 0 or sample_rate <= 0:
            raise ValueError("duration and sample_rate must be positive")
        self.sample_rate = sample_rate
        self.num_samples = round(duration * sample_rate)
        if self.num_samples < 1:
            raise ValueError("The requested segment contains no samples")
        self.duration = self.num_samples / sample_rate
        self.transforms = transforms
        cache = (
            Path(data_dir)
            if data_dir is not None
            else ROOT_PATH / "data/datasets/librimix"
        )
        root = self._prepare(cache, repo_id, revision, download)
        self.data = [
            {
                key: root / folder / path.name
                for key, folder in (
                    ("mixture", "mix_clean"),
                    ("s1", "s1"),
                    ("s2", "s2"),
                )
            }
            for path in sorted((root / "mix_clean").glob("*.wav"))
        ]
        if not self.data:
            raise RuntimeError(f"No mixture WAV files found in {root}")
        for entry in self.data:
            if not all(path.is_file() for path in entry.values()):
                raise FileNotFoundError(
                    f"Incomplete LibriMix triplet: {entry['mixture'].name}"
                )

    @staticmethod
    def _prepare(cache, repo_id, revision, download):
        target = cache / repo_id.replace("/", "--") / revision / "dev"
        if (target / ".ready.json").is_file():
            return target
        if not download:
            raise FileNotFoundError(
                f"LibriMix is not cached at {target}; enable download"
            )
        cache.mkdir(parents=True, exist_ok=True)
        with FileLock(str(cache / "prepare.lock")):
            if (target / ".ready.json").is_file():
                return target
            if target.exists():
                raise RuntimeError(
                    f"Incomplete cache at {target}; rename it before retrying"
                )
            from huggingface_hub import hf_hub_download

            logging.getLogger(__name__).info("Downloading Libri2Mix dev to %s", cache)
            archive_path = hf_hub_download(
                repo_id=repo_id,
                repo_type="dataset",
                revision=revision,
                filename="Libri2Mix_16k_min_dev.zip",
                cache_dir=str(cache / "hf"),
            )
            with TemporaryDirectory(prefix="prepare-", dir=cache) as temporary:
                with zipfile.ZipFile(archive_path) as archive:
                    for name in archive.namelist():
                        if (
                            not name.startswith("Libri2Mix/wav16k/min/dev/")
                            or ".." in Path(name).parts
                        ):
                            raise ValueError(f"Unexpected archive member: {name}")
                    archive.extractall(temporary)
                extracted = Path(temporary) / "Libri2Mix/wav16k/min/dev"
                mixtures = sorted((extracted / "mix_clean").glob("*.wav"))
                if not mixtures or not all(
                    (extracted / source / path.name).is_file()
                    for path in mixtures
                    for source in ("s1", "s2")
                ):
                    raise RuntimeError(
                        "LibriMix archive is missing paired mix_clean/s1/s2 WAVs"
                    )
                (extracted / ".ready.json").write_text(
                    json.dumps(
                        {
                            "repo_id": repo_id,
                            "revision": revision,
                            "examples": len(mixtures),
                        }
                    )
                )
                target.parent.mkdir(parents=True, exist_ok=True)
                extracted.rename(target)
        return target

    def __len__(self):
        return len(self.data)

    def __getitem__(self, index):
        entry = self.data[index]
        info = sf.info(entry["mixture"])
        input_samples = round(self.duration * info.samplerate)
        start = max((info.frames - input_samples) // 2, 0)
        item = {}
        for key, path in entry.items():
            with sf.SoundFile(path) as audio:
                if (
                    audio.channels != 1
                    or audio.samplerate != info.samplerate
                    or audio.frames != info.frames
                ):
                    raise ValueError(
                        f"LibriMix sources must be aligned mono WAVs: {path}"
                    )
                audio.seek(start)
                waveform = audio.read(input_samples, dtype="float32")
            if info.samplerate != self.sample_rate:
                from scipy.signal import resample_poly

                divisor = math.gcd(info.samplerate, self.sample_rate)
                waveform = resample_poly(
                    waveform,
                    self.sample_rate // divisor,
                    info.samplerate // divisor,
                )
            tensor = torch.from_numpy(waveform).float()[: self.num_samples]
            item[key] = torch.nn.functional.pad(
                tensor, (0, self.num_samples - tensor.numel())
            )
        item.update(filename=entry["mixture"].name, sample_rate=self.sample_rate)
        return self.transforms(item) if self.transforms is not None else item
