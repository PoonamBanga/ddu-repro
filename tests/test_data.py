import numpy as np
import pytest

pytest.importorskip("torchvision")
torch = pytest.importorskip("torch")

from ddu.data import holdout_split, train_indices  # noqa: E402
from ddu.models import ResNet18  # noqa: E402
from ddu.utils import load_model_from_checkpoint  # noqa: E402


def test_train_indices_exclude_the_held_out_images():
    idx = train_indices(5000, seed=0)
    _, held_out = holdout_split(50000, 5000, 0)
    assert len(idx) == 45000 and len(set(idx)) == 45000
    assert not set(idx) & set(held_out)
    assert set(idx) | set(held_out) == set(range(50000))


def test_train_indices_depend_on_seed_and_are_reproducible():
    assert train_indices(5000, seed=1) == train_indices(5000, seed=1)
    assert train_indices(5000, seed=1) != train_indices(5000, seed=2)


def test_no_holdout_means_all_images():
    assert train_indices(0, seed=0) is None


def test_evaluate_can_rebuild_the_training_split_from_a_checkpoint(tmp_path):
    # evaluate.py fits the density on train_indices(holdout, seed) read back from the checkpoint,
    # so those must be saved there and give the same split train.py used.
    args = {"spectral_norm": False, "mod": True, "coeff": 3.0, "holdout": 5000, "seed": 3}
    path = tmp_path / "final.pt"
    torch.save({"model": ResNet18(mod=True).state_dict(), "args": args}, path)
    model = load_model_from_checkpoint(str(path))
    rebuilt = train_indices(model.train_args["holdout"], model.train_args["seed"])
    assert np.array_equal(rebuilt, train_indices(5000, seed=3))
