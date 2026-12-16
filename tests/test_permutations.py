import pytest
from genetic_search_lib.permutations import  (
    build_permutation,
    is_valid_permutation,
    encode_permutation,
    decode_permutation,
    combination,
    swap_adjacent_residual_blocks
)

def test_build_permutation():
    even_indices = ["a0", "a1", "a2"]
    odd_indices = ["b0", "b1", "b2"]
    final_index = "c0"

    permutation = build_permutation(even_indices, odd_indices, final_index)

    assert permutation == ("a0", "b0", "a1", "b1", "a2", "b2", "c0")

def test_valid_permutations(layer_store, initial_permutation):
    assert is_valid_permutation(initial_permutation, layer_store)

    test_permutation = (initial_permutation[2],) + initial_permutation[1:]
    assert not is_valid_permutation(test_permutation, layer_store)

    test_permutation = (initial_permutation[1], initial_permutation[0], ) + initial_permutation[2:]
    assert not is_valid_permutation(test_permutation, layer_store)

    test_permutation = initial_permutation[:-1]
    assert not is_valid_permutation(test_permutation, layer_store)

    test_permutation = initial_permutation[:-2] + (initial_permutation[-1], initial_permutation[-2])
    assert not is_valid_permutation(test_permutation, layer_store)

    test_permutation = ("fake_layer",) + initial_permutation[1:]
    assert not is_valid_permutation(test_permutation, layer_store)

def test_permutation_encoding(initial_permutation):
    assert decode_permutation(encode_permutation(initial_permutation)) == initial_permutation

def test_permutation_combination(layer_store, initial_permutation):
    new_permutation = combination(initial_permutation, initial_permutation, 1, 1, 3, initial_permutation[-1])
    assert is_valid_permutation(new_permutation, layer_store)
    assert new_permutation[3] == initial_permutation[1]

    new_permutation = combination(initial_permutation, initial_permutation, 1, 2, 3, initial_permutation[-1])
    assert is_valid_permutation(new_permutation, layer_store)
    assert new_permutation[4] == initial_permutation[2]

    new_permutation = combination(initial_permutation, initial_permutation, 0, 2, 2, initial_permutation[-1])
    assert is_valid_permutation(new_permutation, layer_store)
    assert new_permutation[1] == initial_permutation[3]

    new_permutation = combination(initial_permutation, initial_permutation, 0, 3, 2, initial_permutation[-1])
    assert is_valid_permutation(new_permutation, layer_store)
    assert new_permutation[2] == initial_permutation[0]

    with pytest.raises(ValueError):
        combination(initial_permutation, initial_permutation, 1, 1, 2, initial_permutation[-1])

    with pytest.raises(ValueError):
        combination(initial_permutation, initial_permutation, 0, 1, 1, initial_permutation[-1])

    with pytest.raises(ValueError):
        combination(initial_permutation, initial_permutation, 0, 6, 92, initial_permutation[-1])


def test_swap_residual_blocks(layer_store, initial_permutation):
    swapped_permutation = swap_adjacent_residual_blocks(initial_permutation, 0, initial_permutation[-1])
    assert is_valid_permutation(swapped_permutation, layer_store)
    assert swapped_permutation[2] == initial_permutation[0]
    assert swapped_permutation[3] == initial_permutation[1]

    swapped_permutation = swap_adjacent_residual_blocks(swapped_permutation, 0, swapped_permutation[-1])
    assert is_valid_permutation(swapped_permutation, layer_store)
    assert swapped_permutation == initial_permutation