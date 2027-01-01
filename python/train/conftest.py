import pytest
import torch
from catan_engine import Engine


@pytest.fixture
def endpoints() -> torch.Tensor:
    return torch.from_numpy(Engine.road_endpoints())


@pytest.fixture
def tile_nodes() -> torch.Tensor:
    return torch.from_numpy(Engine.tile_nodes())
