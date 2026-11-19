import torch
from torch.nn.utils.rnn import pad_sequence

def collate_fn(dataset_items: list[dict]):
    """
    Collate and pad fields in the dataset items.
    Converts individual items into a batch.

    Args:
        dataset_items (list[dict]): list of objects from
            dataset.__getitem__.
    Returns:
        result_batch (dict[Tensor]): dict, containing batch-version
            of the tensors.
    """

    result_batch = {}

    mixtures = [item["mixture"] for item in dataset_items]
    lengths = torch.tensor([wave.shape[0] for wave in mixtures])
    padded_mixtures = pad_sequence(mixtures, batch_first=True)

    sources = [item["sources"].T for item in dataset_items]
    padded_sources = pad_sequence(sources, batch_first=True)
    padded_sources = padded_sources.transpose(1, 2)

    filenames = [item['filename'] for item in dataset_items]
    
    sample_rate = dataset_items[0]['sample_rate']
    assert all(item['sample_rate'] == sample_rate for item in dataset_items)

    result_batch = {
        'mixture': padded_mixtures,
        'sources': padded_sources,
        'lengths': lengths,
        'filename': filenames,
        'sample_rate': sample_rate,
    }

    if "mouths1" in dataset_items[0]:
        for name in ["mouths1", "mouths2"]:
            result_batch[name] = torch.stack(
                [item[name] for item in dataset_items]
            )

    return result_batch
