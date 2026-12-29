"""Claim 3: Dirty-MNIST data, the 1-channel model, the metrics, and train -> evaluate -> plot
end to end on small fake data (no downloads)."""
import json
import runpy
import sys
from pathlib import Path

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("torchvision")
import torch.nn as nn  # noqa: E402
from torch.utils.data import ConcatDataset, Subset, TensorDataset  # noqa: E402

import ddu.data as data_mod  # noqa: E402
from ddu import dirty_mnist_metrics  # noqa: E402
from ddu.data import (AmbiguousMNIST, MNIST_MEAN, MNIST_STD, load_ambiguous_mnist,  # noqa: E402
                      locate_dirty_mnist_items, train_indices)
from ddu.models import ResNet18, conv_operator_norm, make_conv  # noqa: E402
from ddu.utils import build_model  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
K = 10


def write_fake_amnist(root: Path, n_unique=40, seed=0):
    """Files shaped like the release: float pixels in [0, 1] (N, 1, 28, 28), labels (N, 10) int64."""
    g = torch.Generator().manual_seed(seed)
    samples = torch.rand(n_unique, 1, 28, 28, generator=g)
    labels = torch.randint(0, 10, (n_unique, K), generator=g)
    root.mkdir(parents=True, exist_ok=True)
    torch.save(samples, root / "amnist_samples.pt")
    torch.save(labels, root / "amnist_labels.pt")
    return samples, labels


@pytest.fixture
def no_md5(monkeypatch):
    monkeypatch.setattr(data_mod, "AMNIST_FILES", {f: None for f in data_mod.AMNIST_FILES})


# --- data ---------------------------------------------------------------------------------------

def test_ambiguous_mnist_repeats_each_image_once_per_label_in_official_order(tmp_path, no_md5):
    samples, labels = write_fake_amnist(tmp_path)
    ds = AmbiguousMNIST(str(tmp_path), train=True, download=False)
    assert len(ds) == 20 * K  # first half of the unique images are training images
    for i in [0, 1, 9, 10, 57, len(ds) - 1]:
        x, y = ds[i]
        j, c = divmod(i, K)
        assert torch.allclose(x, (samples[j] - MNIST_MEAN) / MNIST_STD)
        assert y == labels[j, c]


def test_ambiguous_mnist_test_split_is_the_second_half(tmp_path, no_md5):
    samples, labels = write_fake_amnist(tmp_path)
    x, y = load_ambiguous_mnist(str(tmp_path), train=False, download=False)
    assert torch.allclose(x, (samples[20:] - MNIST_MEAN) / MNIST_STD)
    assert torch.equal(y, labels[20:])


def test_ambiguous_mnist_rejects_unnormalised_pixels(tmp_path, no_md5):
    torch.save(torch.rand(4, 1, 28, 28) * 255, tmp_path / "amnist_samples.pt")
    torch.save(torch.zeros(4, K, dtype=torch.long), tmp_path / "amnist_labels.pt")
    with pytest.raises(ValueError, match=r"\[0, 1\]"):
        load_ambiguous_mnist(str(tmp_path), train=True, download=False)


def test_located_items_match_the_concatenated_dataset(tmp_path, no_md5):
    write_fake_amnist(tmp_path)
    n_mnist = 30
    mnist = TensorDataset(torch.randn(n_mnist, 1, 28, 28), torch.randint(0, 10, (n_mnist,)))
    amb = AmbiguousMNIST(str(tmp_path), train=True, download=False)
    dirty = ConcatDataset([mnist, amb])
    idx = train_indices(23, seed=4, n=len(dirty))
    is_mnist, row, col = locate_dirty_mnist_items(idx, n_mnist, K)
    for i, (m, r, c) in zip(idx, zip(is_mnist, row, col)):
        x, y = dirty[i]
        if m:
            assert torch.equal(x, mnist.tensors[0][r]) and y == mnist.tensors[1][r]
        else:
            assert torch.equal(x, amb.images[r]) and y == amb.labels[r, c]


def test_dirty_mnist_split_holds_out_ten_percent():
    idx = train_indices(12000, seed=0, n=120000)
    assert len(idx) == 108000 and len(set(idx)) == 108000


# --- model --------------------------------------------------------------------------------------

def test_mnist_model_shapes_and_spectral_norm_input_sizes():
    m = ResNet18(spectral_norm=True, in_channels=1, input_size=28).eval()
    x = torch.randn(2, 1, 28, 28)
    assert m(x).shape == (2, 10) and m.features(x).shape == (2, 512)
    # As the official code: stages see 28, 28, 14, 7 pixels; 7 -> 4 after the last stride (rounded up).
    sizes = [blk.conv1.parametrizations.weight[0].input_shape[2:] for stage in m.layers for blk in stage]
    assert sizes == [(28, 28), (28, 28), (28, 28), (14, 14), (14, 14), (7, 7), (7, 7), (4, 4)]
    assert m.layers[3][1].conv2.parametrizations.weight[0].input_shape == (1, 512, 4, 4)


def test_conv_operator_norm_is_bounded_for_odd_input_with_stride():
    torch.manual_seed(0)
    conv = make_conv(3, 4, 3, 2, input_size=7, spectral_norm=True, coeff=0.5, n_power_iterations=1)
    conv.train()
    for _ in range(50):
        _ = conv.weight
    assert conv_operator_norm(conv, 7) <= 0.5 * 1.02


def test_build_model_reads_the_dataset_from_checkpoint_args():
    base = {"spectral_norm": True, "mod": False, "coeff": 3.0}
    assert build_model({**base, "dataset": "dirty_mnist"}).conv1.in_channels == 1
    assert build_model(base).conv1.in_channels == 3  # checkpoints from before Claim 3 are CIFAR-10
    assert isinstance(build_model(base).conv1, nn.Conv2d)


# --- metrics ------------------------------------------------------------------------------------

def _fake_features(seed=0, n=60, d=6):
    """Clean and ambiguous digits share the in-distribution feature clusters; ambiguous ones have
    flat logits; OOD features are far away but get confident logits."""
    rng = np.random.default_rng(seed)
    centres = rng.normal(0, 5, (10, d))

    def make(n, logits_scale, far=False, multi=False):
        y = rng.integers(0, 10, n)
        f = centres[y] + rng.normal(0, 1, (n, d)) + (40 if far else 0)
        logits = np.eye(10)[y] * logits_scale + rng.normal(0, 0.1, (n, 10))
        labels = np.stack([y] + [rng.integers(0, 10, n) for _ in range(K - 1)], 1) if multi else y
        return logits, f.astype(np.float32), labels

    return {"mnist_train": make(n * 10, 10), "amnist_train": make(n, 0.5, multi=True),
            "mnist_test": make(n, 10), "amnist_test": make(n, 0.5, multi=True),
            "fashion_mnist_test": make(n, 10, far=True)}


def test_claim3_metrics_show_the_expected_pattern_on_fake_features():
    data = _fake_features()
    gda = dirty_mnist_metrics.fit_gda(data, None)
    res = dirty_mnist_metrics.compute_results(data, gda, dirty_mnist_metrics.score_test_sets(data, gda))
    a = res["claim3_auroc"]
    assert a["mnist_vs_ambiguous"]["softmax_entropy"] > 0.95       # entropy sees ambiguity
    assert a["ambiguous_vs_fashion_mnist"]["softmax_entropy"] < 0.1  # ...but not OOD
    assert a["ambiguous_vs_fashion_mnist"]["gda_density"] > 0.99    # density sees OOD
    assert res["ood_auroc"]["fashion_mnist_test"]["gda_density"] > 0.99
    assert res["gda_fit_pairs"] == 600 + 60 * K


def test_density_fit_pairs_use_each_ambiguous_label_once():
    data = _fake_features()
    feats, labels = dirty_mnist_metrics.density_fit_pairs(data, None)
    amb_labels = data["amnist_train"][2]
    assert len(labels) == 600 + 60 * K
    assert np.array_equal(labels[600:], amb_labels.reshape(-1))
    assert np.array_equal(feats[600:], np.repeat(data["amnist_train"][1], K, axis=0))


def test_dirty_test_set_repeats_ambiguous_images_like_the_official_test_set():
    data = _fake_features()
    gda = dirty_mnist_metrics.fit_gda(data, None)
    res = dirty_mnist_metrics.compute_results(data, gda, dirty_mnist_metrics.score_test_sets(data, gda))
    # accuracy over MNIST test + each ambiguous image once per label
    probs_m = dirty_mnist_metrics.softmax(data["mnist_test"][0])
    probs_a = dirty_mnist_metrics.softmax(data["amnist_test"][0])
    pred = np.concatenate([probs_m.argmax(1), np.repeat(probs_a.argmax(1), K)])
    truth = np.concatenate([data["mnist_test"][2], data["amnist_test"][2].reshape(-1)])
    assert res["test_accuracy"] == pytest.approx((pred == truth).mean())


def test_label_entropy():
    labels = np.array([[3] * K, [0, 1] * (K // 2)])
    assert np.allclose(dirty_mnist_metrics.label_entropy(labels), [0.0, np.log(2)])


# --- end to end -----------------------------------------------------------------------------------

def test_train_evaluate_plot_end_to_end_on_fake_data(tmp_path, monkeypatch, no_md5):
    """train.py -> evaluate_dirty_mnist.py -> plot_dirty_mnist.py -> summarise.py, on CPU, with
    MNIST and Fashion-MNIST replaced by random tensors (no downloads)."""
    data_dir = tmp_path / "data"
    write_fake_amnist(data_dir, n_unique=40)
    g = torch.Generator().manual_seed(1)

    def fake_mnist(name, root, train):
        n = 64 if train else 32
        return torch.randn(n, 1, 28, 28, generator=g), torch.randint(0, 10, (n,), generator=g)

    monkeypatch.setattr(data_mod, "load_mnist", fake_mnist)
    run, res = tmp_path / "runs" / "dmnist_sn_seed0", tmp_path / "results" / "dmnist_sn_seed0"

    def run_script(name, *argv):
        monkeypatch.setattr(sys, "argv", [name, *argv])
        runpy.run_path(str(ROOT / "scripts" / name), run_name="__main__")

    # Train on everything (--holdout 0): the fake MNIST has only 64 training images.
    run_script("train.py", "--dataset", "dirty_mnist", "--spectral-norm", "--epochs", "1", "--holdout", "0",
               "--batch-size", "32", "--num-workers", "0", "--data-dir", str(data_dir), "--out", str(run))
    ckpt = torch.load(run / "final.pt", map_location="cpu")
    assert ckpt["args"]["dataset"] == "dirty_mnist" and ckpt["args"]["milestones"] == [25, 40]

    run_script("evaluate_dirty_mnist.py", "--ckpt", str(run / "final.pt"), "--data-dir", str(data_dir),
               "--out", str(res), "--batch-size", "32")
    out = json.loads((res / "results.json").read_text())
    assert out["gda_fit_pairs"] == 64 + 20 * K
    assert set(out["claim3_auroc"]) == {"mnist_vs_ambiguous", "ambiguous_vs_fashion_mnist"}

    figs = tmp_path / "figures"
    run_script("plot_dirty_mnist.py", str(run), "--results-root", str(tmp_path / "results"), "--out", str(figs))
    assert (figs / "dirty_mnist.png").stat().st_size > 0
    assert (figs / "dirty_mnist_training.png").stat().st_size > 0

    run_script("summarise.py", str(res), "--label", "fake")


def test_evaluate_refuses_a_cifar_checkpoint(tmp_path, monkeypatch):
    path = tmp_path / "final.pt"
    torch.save({"model": ResNet18().state_dict(), "args": {"spectral_norm": False, "coeff": 3.0,
                                                           "holdout": 0, "seed": 0}}, path)
    monkeypatch.setattr(sys, "argv", ["x", "--ckpt", str(path), "--out", str(tmp_path / "r")])
    with pytest.raises(SystemExit, match="not trained on Dirty-MNIST"):
        runpy.run_path(str(ROOT / "scripts" / "evaluate_dirty_mnist.py"), run_name="__main__")
