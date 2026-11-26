"""
Build separation batches with padded audio and stacked mouth videos.
"""

import torch
from torch.nn.utils.rnn import pad_sequence


def collate_fn(dataset_items: list[dict]):
    """
    Pad audio to the longest mixture and stack fixed-size video tensors.

    Args:
        dataset_items (list[dict]): Samples with mixture (T,), filename and a common
            sample_rate; sources and mouth videos are optional.

    Returns:
        batch (dict): mixture (B, T_max), lengths (B,), filenames and sample_rate.
            sources (B, 2, T_max) is included when every sample has references.
            Mouth videos are stacked without temporal padding and must have equal
            shapes.
    """

    result_batch = {}

    mixtures = [item["mixture"] for item in dataset_items]
    lengths = torch.tensor([wave.shape[0] for wave in mixtures])
    padded_mixtures = pad_sequence(mixtures, batch_first=True)

    filenames = [item["filename"] for item in dataset_items]

    sample_rate = dataset_items[0]["sample_rate"]
    assert all(item["sample_rate"] == sample_rate for item in dataset_items)

    result_batch = {
        "mixture": padded_mixtures,
        "lengths": lengths,
        "filename": filenames,
        "sample_rate": sample_rate,
    }

    if all("sources" in item for item in dataset_items):
        sources = [item["sources"].T for item in dataset_items]
        result_batch["sources"] = pad_sequence(sources, batch_first=True).transpose(1, 2)

    if "mouths1" in dataset_items[0]:
        for name in ["mouths1", "mouths2"]:
            result_batch[name] = torch.stack([item[name] for item in dataset_items])

    return result_batch
