"""
Random seeds, run directories, provenance and experiment logging initialization.
"""

import logging
import os
import random
import secrets
import shutil
import string
import subprocess

import numpy as np
import torch
from omegaconf import OmegaConf

from src.logger.logger import setup_logging
from src.utils.io_utils import ROOT_PATH


def set_worker_seed(worker_id):
    """
    Set seed for each dataloader worker.

    For more info, see https://pytorch.org/docs/stable/notes/randomness.html

    Args:
        worker_id (int): id of the worker.
    """
    worker_seed = torch.initial_seed() % 2**32
    np.random.seed(worker_seed)
    random.seed(worker_seed)


def set_random_seed(seed):
    """
    Seed Python, NumPy and PyTorch and select deterministic cuDNN behavior.

    Args:
        seed (int): Shared random seed.
    """
    # fix random seeds for reproducibility
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    # benchmark=True works faster but reproducibility decreases
    torch.backends.cudnn.benchmark = False
    np.random.seed(seed)
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)


# https://github.com/wandb/wandb/blob/main/wandb/sdk/lib/runid.py
def generate_id(length: int = 8) -> str:
    """
    Generate a random base-36 string of `length` digits.

    Args:
        length (int): length of a string.
    Returns:
        run_id (str): base-36 string with an experiment id.
    """
    # There are ~2.8T base-36 8-digit strings. If we generate 210k ids,
    # we'll have a ~1% chance of collision.
    alphabet = string.ascii_lowercase + string.digits
    return "".join(secrets.choice(alphabet) for _ in range(length))


def log_git_commit_and_patch(save_dir):
    """
    Save the current commit ID and tracked/staged changes for reproducibility.

    Args:
        save_dir (Path): Experiment directory for git_commit.txt and git_diff.patch.
    """
    print("Logging git commit and patch...")
    commit_path = save_dir / "git_commit.txt"
    patch_path = save_dir / "git_diff.patch"
    with commit_path.open("w") as f:
        subprocess.call(["git", "rev-parse", "HEAD"], stdout=f)
    with patch_path.open("w") as f:
        subprocess.call(["git", "diff", "HEAD"], stdout=f)


def resume_config(save_dir):
    """
    Get run_id from resume config to continue logging
    to the same experiment.

    Args:
        save_dir (Path): path to the directory with the run config.
    Returns:
        run_id (str): base-36 string with experiment id.
    """
    saved_config = OmegaConf.load(save_dir / "config.yaml")
    run_id = saved_config.writer.run_id
    print(f"Resuming training from run {run_id}...")
    return run_id


def saving_init(save_dir, config):
    """
    Prepare the run directory, Comet identity and saved configuration.

    An existing directory is reused for resume; override removes its previous
    contents. A new directory receives a new experiment ID. Git provenance is
    saved after updating the writer fields in config.

    Args:
        save_dir (Path): Experiment output directory.
        config (DictConfig): Mutable training configuration.
    """
    run_id = None

    if save_dir.exists():
        if config.trainer.get("resume_from") is not None:
            run_id = resume_config(save_dir)
        elif config.trainer.override:
            print(f"Overriding save directory '{save_dir}'...")
            shutil.rmtree(str(save_dir))
        elif not config.trainer.override:
            raise ValueError(
                "Save directory exists. Change the name or set override=True"
            )

    save_dir.mkdir(exist_ok=True, parents=True)

    resume_experiment = run_id is not None
    if run_id is None:
        run_id = generate_id(length=config.writer.id_length)

    OmegaConf.set_struct(config, False)
    config.writer.run_id = run_id
    config.writer.resume_experiment = config.writer.get(
        "resume_experiment", resume_experiment
    )
    OmegaConf.set_struct(config, True)

    OmegaConf.save(config, save_dir / "config.yaml")

    log_git_commit_and_patch(save_dir)


def setup_saving_and_logging(config):
    """
    Initialize the run directory and Python logger, appending logs on resume.

    Args:
        config (DictConfig): Configuration with trainer.save_dir and writer.run_name.

    Returns:
        logger (Logger): Configured train logger.
    """
    save_dir = ROOT_PATH / config.trainer.save_dir / config.writer.run_name
    saving_init(save_dir, config)

    if config.trainer.get("resume_from") is not None:
        setup_logging(save_dir, append=True)
    else:
        setup_logging(save_dir, append=False)
    logger = logging.getLogger("train")
    logger.setLevel(logging.DEBUG)

    return logger
