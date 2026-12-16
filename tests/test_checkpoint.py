from genetic_search_lib.config import SearchState
from genetic_search_lib.permutations import encode_permutation
from genetic_search_lib.checkpoints import save_checkpoint, load_checkpoint


def test_checkpoint(initial_permutation, tmp_path):
    assert load_checkpoint(tmp_path) is None

    state = SearchState(
        population=[initial_permutation],
        population_losses=[1.25],
        loss_cache={encode_permutation(initial_permutation): 1.25},
        best_permutation=initial_permutation,
        best_loss=1.25,
        generation=3,
        block_size=2,
    )

    save_checkpoint(state, tmp_path)
    assert tmp_path.joinpath("latest.pt").exists()
    assert tmp_path.joinpath("summary.json").exists()
    assert not tmp_path.joinpath("latest.tmp").exists()
    assert not tmp_path.joinpath("summary.tmp").exists()

    loaded = load_checkpoint(tmp_path)
    assert loaded == state