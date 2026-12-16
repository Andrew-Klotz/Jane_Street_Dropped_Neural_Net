import pytest
import torch
from genetic_search_lib.model import load_layers
from genetic_search_lib.permutations import build_permutation

@pytest.fixture(scope="session")
def layer_store():
    return load_layers(torch.device("cpu"))

@pytest.fixture(scope="session")
def initial_permutation(layer_store):
    return build_permutation(layer_store.even_layers, layer_store.odd_layers, layer_store.final_layer_id)