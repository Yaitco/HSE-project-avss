"""
Hydra entry point for custom-directory separation and optional reference metrics.
"""

import warnings
from pathlib import Path

import hydra
import torch
from hydra.utils import instantiate, to_absolute_path

from src.datasets.data_utils import get_dataloaders
from src.trainer import Inferencer
from src.utils.init_utils import set_random_seed

warnings.filterwarnings("ignore", category=UserWarning)


@hydra.main(version_base=None, config_path="src/configs", config_name="inference")
def main(config):
    """
    Run configured evaluation loaders and export separated audio.

    Custom inputs may omit references; metrics are then skipped. Relative output
    paths are resolved against the original working directory.

    Args:
        config (DictConfig): Model, dataset, metric and inferencer configuration.
    """
    set_random_seed(config.inferencer.seed)

    if config.inferencer.device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    else:
        device = config.inferencer.device

    dataloaders, batch_transforms = get_dataloaders(config, device)

    model = instantiate(config.model).to(device)
    print(model)

    metrics = instantiate(config.metrics)

    save_path = Path(to_absolute_path(config.inferencer.save_path))
    save_path.mkdir(exist_ok=True, parents=True)

    inferencer = Inferencer(
        model=model,
        config=config,
        device=device,
        dataloaders=dataloaders,
        batch_transforms=batch_transforms,
        save_path=save_path,
        metrics=metrics,
        skip_model_load=False,
    )

    logs = inferencer.run_inference()

    for part in logs.keys():
        for key, value in logs[part].items():
            full_key = part + "_" + key
            print(f"    {full_key:15s}: {value}")


if __name__ == "__main__":
    main()
