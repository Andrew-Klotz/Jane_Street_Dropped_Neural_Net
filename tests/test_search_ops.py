import torch
import pytest

from genetic_search_lib.config import DatasetBundle
from genetic_search_lib.permutations import swap_adjacent_residual_blocks, permutation_to_index_sequences
from genetic_search_lib.model import evaluate_permutations, prefix_states_for_permutation
from genetic_search_lib.search_ops import evaluate_adjacent_block_swap_loss


def test_optimization_matches_full_eval(initial_permutation, layer_store):
    torch.manual_seed(0)
    test_data = DatasetBundle(torch.randn(8, 48), torch.randn(8), torch.arange(8))

    swapped_permutation = swap_adjacent_residual_blocks(initial_permutation, 5, layer_store.final_layer_id)

    full_loss = evaluate_permutations([swapped_permutation], layer_store, test_data, test_data.sample_full)[0]
    even_indices, odd_indices = permutation_to_index_sequences(initial_permutation, layer_store, test_data.inputs.device)
    prefix_states = prefix_states_for_permutation(even_indices, odd_indices, layer_store, test_data.inputs)
    optimized_loss = evaluate_adjacent_block_swap_loss(even_indices, odd_indices, prefix_states, 5, layer_store, test_data)

    assert pytest.approx(full_loss, abs=1e-5) == optimized_loss