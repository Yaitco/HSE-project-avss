"""
Construct partition loaders and move batch transforms to the target device.
"""

from itertools import repeat

from hydra.utils import instantiate

from src.datasets.collate import collate_fn
from src.utils.init_utils import set_worker_seed


def inf_loop(dataloader):
    """
    Repeat a finite loader indefinitely, starting a new sampler pass each time.

    Args:
        dataloader (DataLoader): Finite partition loader.

    Yields:
        batch (dict): The next collated batch.
    """
    for loader in repeat(dataloader):
        yield from loader


def move_batch_transforms_to_device(batch_transforms, device):
    """
    Move each configured tensor transform to the model device in place.

    Args:
        batch_transforms (dict): Partition-to-field mappings of nn.Module transforms or
            None.
        device (str | torch.device): Target device.
    """
    for transform_type in batch_transforms.keys():
        transforms = batch_transforms.get(transform_type)
        if transforms is not None:
            for transform_name in transforms.keys():
                transforms[transform_name] = transforms[transform_name].to(device)


def get_dataloaders(config, device):
    """
    Instantiate datasets, source-pair samplers and collated partition loaders.

    Training loaders drop incomplete batches. Only training without a custom
    sampler uses shuffle; evaluation preserves the dataset order.

    Args:
        config (DictConfig): Dataset, sampler, DataLoader and transform configuration.
        device (str | torch.device): Device for batch transforms.

    Returns:
        dataloaders (dict[str, DataLoader]): One loader per configured partition.
        batch_transforms (dict): Instantiated device-side transforms.
    """
    # transforms or augmentations init
    batch_transforms = instantiate(config.transforms.batch_transforms)
    move_batch_transforms_to_device(batch_transforms, device)

    # dataset partitions init
    datasets = instantiate(config.datasets)  # instance transforms are defined inside

    # dataloaders init
    dataloaders = {}
    for dataset_partition in config.datasets.keys():
        dataset = datasets[dataset_partition]
        sampler_config = config.get("samplers", {}).get(dataset_partition)
        sampler = (
            instantiate(sampler_config, n_sources=len(dataset.data))
            if sampler_config is not None
            else None
        )

        assert config.dataloader.batch_size <= len(dataset), (
            f"The batch size ({config.dataloader.batch_size}) cannot "
            f"be larger than the dataset length ({len(dataset)})"
        )

        partition_dataloader = instantiate(
            config.dataloader,
            dataset=dataset,
            collate_fn=collate_fn,
            drop_last=(dataset_partition == "train"),
            shuffle=(dataset_partition == "train" and sampler is None),
            sampler=sampler,
            worker_init_fn=set_worker_seed,
        )
        dataloaders[dataset_partition] = partition_dataloader

    return dataloaders, batch_transforms
