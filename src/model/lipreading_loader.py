"""Scaffold for loading the permitted pretrained Lipreading extractor."""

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
    """Construct Lipreading, strictly load its weights, then wrap in VideoEncoder.

    config_path/checkpoint_path are relative to repo_dir unless absolute.
    Build on CPU; train.py moves the complete AV model to its target device.
    Expected raw extractor output: [B, F, 512], not class logits [B, 500].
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
