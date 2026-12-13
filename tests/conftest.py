import pytest
import torch

from muser import Config, MuSeR


@pytest.fixture(autouse=True)
def reproducible():
    torch.manual_seed(23)
    torch.set_num_threads(1)


@pytest.fixture
def cfg():
    return Config(
        width=12,
        heads=3,
        layers=1,
        interests=3,
        dropout=0.0,
        max_history=80,
        recent=2,
        middle_end=6,
        middle_stride=2,
        early_stride=4,
        train_stride=1,
        batch_size=8,
        negatives=4,
    )


@pytest.fixture
def model(cfg):
    return MuSeR(30, cfg, torch.randn(30, 5)).eval()
