"""train.py refuses a run whose folder name contradicts its flags (e.g. runs/sn_seed1 without SN)."""
import subprocess
import sys
from pathlib import Path

import pytest

pytest.importorskip("torch")
from ddu.utils import run_name_mismatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("out,dataset,sn,seed,mod", [
    ("runs/sn_seed1", "cifar10", True, 1, True),
    ("/kaggle/working/runs/nosn_seed2", "cifar10", False, 2, True),
    ("runs/dmnist_sn_seed0", "dirty_mnist", True, 0, False),
    ("runs/dmnist_nosn_seed2", "dirty_mnist", False, 2, False),
    ("runs/smoke", "cifar10", False, 0, False),          # other names are not checked
])
def test_matching_names_pass(out, dataset, sn, seed, mod):
    assert run_name_mismatch(out, dataset, sn, seed, mod) is None


@pytest.mark.parametrize("out,dataset,sn,seed,mod,bad", [
    ("runs/sn_seed1", "cifar10", False, 2, True, ["spectral_norm", "seed"]),   # the 26 Dec Kaggle mix-up
    ("runs/nosn_seed0", "cifar10", False, 0, False, ["mod"]),
    ("runs/dmnist_sn_seed1", "cifar10", True, 1, True, ["dataset", "mod"]),
    ("runs/sn_seed0", "dirty_mnist", True, 0, False, ["dataset", "mod"]),
])
def test_mismatches_are_reported(out, dataset, sn, seed, mod, bad):
    msg = run_name_mismatch(out, dataset, sn, seed, mod)
    assert msg is not None
    for k in bad:
        assert k in msg


def test_train_refuses_before_training(tmp_path):
    out = tmp_path / "sn_seed1"
    r = subprocess.run([sys.executable, "scripts/train.py", "--mod", "--seed", "2", "--out", str(out)],
                       cwd=ROOT, capture_output=True, text=True)
    assert r.returncode == 2
    assert "does not match its settings" in r.stderr
    assert not out.exists()


def test_no_residual_names():
    assert run_name_mismatch("runs/no_residual_sn_seed0", "cifar10", True, 0, True, no_residual=True) is None
    assert run_name_mismatch("runs/no_residual_nosn_seed1", "cifar10", False, 1, True, no_residual=True) is None
    assert "no_residual" in run_name_mismatch("runs/no_residual_sn_seed0", "cifar10", True, 0, True)
    assert "no_residual" in run_name_mismatch("runs/sn_seed0", "cifar10", True, 0, True, no_residual=True)
