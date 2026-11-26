"""
Read a custom inference directory with optional references and mouth videos.
"""

from pathlib import Path

from src.datasets.avss_dataset import AvssDataset
from src.transforms import MouthsPreprocess, PackSources


class CustomDirDataset(AvssDataset):
    """
    Read a custom inference directory with optional references and mouth videos.
    """

    def __init__(self, data_dir, mouths=False, transforms=None):
        """
        Index audio/mix files in a custom inference directory.

        Args:
            data_dir (str | Path): Root containing audio/mix, optional audio/s1 and
                audio/s2,
                and mouths/<speaker_id>.npz when video is enabled.
            mouths (bool): Load and preprocess mouth crops.
            transforms (Callable | None): Additional transforms applied after internal
                preprocessing.
        """
        self.data_dir = Path(data_dir)
        self.mouths = mouths
        self.transforms = transforms
        self.preprocess_mouths = MouthsPreprocess()
        self.pack_sources = PackSources()
        self.data = [
            path
            for path in sorted((self.data_dir / "audio" / "mix").iterdir())
            if path.is_file() and path.suffix.lower() in {".wav", ".flac", ".mp3"}
        ]

    def __getitem__(self, index):
        """
        Load a mixture with references only when both source files are present.

        Args:
            index (int): Sorted mixture index.

        Returns:
            sample (dict): Mixture (T,), filename and sample_rate; optional sources (2,
                T)
                and preprocessed mouths1/mouths2 (1, F, 88, 88).
        """
        path = self.data[index]
        mixture, sample_rate = self._read_audio(path)
        item = {
            "mixture": mixture,
            "filename": path.name,
            "sample_rate": sample_rate,
        }

        audio_dir = path.parent.parent
        source_paths = [audio_dir / name / path.name for name in ("s1", "s2")]
        if all(source.is_file() for source in source_paths):
            for name, source in zip(("s1", "s2"), source_paths):
                waveform, source_rate = self._read_audio(source)
                assert source_rate == sample_rate
                item[name] = waveform
            item = self.pack_sources(item)

        if self.mouths:
            speaker1, speaker2 = path.stem.split("_")
            for name, speaker in (("mouths1", speaker1), ("mouths2", speaker2)):
                item[name] = self._read_mouths(
                    self.data_dir / "mouths" / f"{speaker}.npz"
                )
            item = self.preprocess_mouths(item)

        if self.transforms is not None:
            item = self.transforms(item)
        return item
