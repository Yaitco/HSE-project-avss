"""
Load the permitted pretrained Lipreading extractor from a local checkout.
"""

import json
import sys
from pathlib import Path

import torch

from src.model.video_encoder import VideoEncoder
from src.utils.io_utils import ROOT_PATH


def build_video_encoder(
    repo_dir: str = "saved/lipreading-extractor",
    config_path: str = "configs/lrw_resnet18_mstcn.json",
    checkpoint_path: str = "models/resnet18_mstcn_video.pth.tar",
    freeze: bool = True,
) -> VideoEncoder:
    """
    Construct Lipreading, strictly load its checkpoint and wrap frame-level features.

    Args:
        repo_dir (str): Checkout path, absolute or relative to the project root.
        config_path (str): Architecture JSON path relative to repo_dir, or absolute.
        checkpoint_path (str): Pretrained weight path relative to repo_dir, or absolute.
        freeze (bool): Disable gradients and keep extractor normalization layers in eval
            mode.

    Returns:
        encoder (VideoEncoder): CPU module producing (B, 512, F) video features.
    """
    repo_path = (ROOT_PATH / Path(repo_dir)).resolve()
    config_file = repo_path / config_path
    checkpoint_file = repo_path / checkpoint_path
    assert (repo_path / "lipreading").exists()
    assert (repo_path / config_file).exists()
    assert (repo_path / checkpoint_path).exists()

    sys.path.append(str(repo_path))

    from lipreading.model import Lipreading

    with open(config_file, "r", encoding="utf-8") as f:
        config = json.load(f)

    tcn_options = {}
    for key in list(config):
        if key.startswith("tcn_"):
            value = config.pop(key)
            tcn_options[key[4:]] = value

    extractor = Lipreading(
        modality="video",
        num_classes=500,
        extract_feats=True,
        tcn_options=tcn_options,
        **config
    )

    checkpoint = torch.load(
        checkpoint_file,
        map_location=torch.device("cpu"),
    )
    extractor.load_state_dict(checkpoint["model_state_dict"], strict=True)

    return VideoEncoder(extractor, freeze=freeze)
