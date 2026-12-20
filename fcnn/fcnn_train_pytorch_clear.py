#!/usr/bin/env python3
"""Cleartext PyTorch counterpart of the SSFP/Noir FCNN training harness.

Reproduces MNIST subset selection, NumPy He initialization draws, batch ordering,
cosine learning-rate schedule, and per-batch evaluation from the Noir harness.
No fixed-point quantization is performed, either at initialization or during
training. Training calculations use float64 PyTorch autograd/SGD, NOT SSFP.

Requirements: Python >=3.11, numpy, torch, MNIST IDX .gz files.

Example:
    python fcnn_train_pytorch_clear.py --mnist-dir ./mnist --epochs 3 \
        --workdir ./pytorch_training

Outputs:
    metrics.csv         one row per SGD update (analogous to the Noir harness)
    epoch_summary.csv   epoch means, final and peak test metrics
    checkpoint.pt       model/optimizer state for --resume (trusted local file)
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import math
import os
import struct
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


INPUT_SIZE = 784
HIDDEN_SIZE_1 = 64
HIDDEN_SIZE_2 = 32
OUTPUT_SIZE = 10
BATCH_SIZE = 64
DEFAULT_TRAIN_SAMPLES = 12_800
DEFAULT_TEST_SAMPLES = 3_200
DEFAULT_EPOCHS = 1  # Use --epochs 3 to reproduce the three-epoch experiment.
DEFAULT_LR_START = 0.1
DEFAULT_LR_END = 0.01

# Keep the matrix shapes and parameter orientation of the Noir program.
PARAMETERS = (
    ("W1", (INPUT_SIZE, HIDDEN_SIZE_1)),
    ("W2", (HIDDEN_SIZE_1, HIDDEN_SIZE_2)),
    ("W3", (HIDDEN_SIZE_2, OUTPUT_SIZE)),
    ("b1", (1, HIDDEN_SIZE_1)),
    ("b2", (1, HIDDEN_SIZE_2)),
    ("b3", (1, OUTPUT_SIZE)),
)

METRIC_COLUMNS = (
    "step", "epoch", "batch", "elapsed_s", "torch_loss_pre",
    "numpy_loss_pre", "numpy_loss_post", "train_accuracy",
    "train_precision_macro", "train_recall_macro", "train_f1_macro",
    "test_accuracy", "test_precision_macro", "test_recall_macro",
    "test_f1_macro", "validation_loss", "learning_rate_requested",
    "learning_rate",
)
SUMMARY_COLUMNS = (
    "epoch", "mean_torch_loss_pre", "final_test_accuracy",
    "peak_test_accuracy", "final_test_precision_macro",
    "final_test_recall_macro", "final_test_f1_macro",
)


def load_idx_images(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as handle:
        header = handle.read(16)
        if len(header) != 16:
            raise ValueError(f"Invalid MNIST image header: {path}")
        magic, count, rows, cols = struct.unpack(">IIII", header)
        if magic != 2051 or rows * cols != INPUT_SIZE:
            raise ValueError(f"Unexpected MNIST image format: {path}")
        raw = np.frombuffer(handle.read(), dtype=np.uint8)
    if raw.size != count * INPUT_SIZE:
        raise ValueError(f"Image payload length mismatch: {path}")
    return raw.reshape(count, INPUT_SIZE).copy()


def load_idx_labels(path: Path) -> np.ndarray:
    with gzip.open(path, "rb") as handle:
        header = handle.read(8)
        if len(header) != 8:
            raise ValueError(f"Invalid MNIST label header: {path}")
        (magic, count) = struct.unpack(">II", header)
        if magic != 2049:
            raise ValueError(f"Unexpected MNIST label format: {path}")
        raw = np.frombuffer(handle.read(), dtype=np.uint8)
    if raw.size != count or np.any(raw >= OUTPUT_SIZE):
        raise ValueError(f"Invalid MNIST labels: {path}")
    return raw.copy()


def load_mnist(mnist_dir: Path):
    return (
        load_idx_images(mnist_dir / "train-images-idx3-ubyte.gz"),
        load_idx_labels(mnist_dir / "train-labels-idx1-ubyte.gz"),
        load_idx_images(mnist_dir / "t10k-images-idx3-ubyte.gz"),
        load_idx_labels(mnist_dir / "t10k-labels-idx1-ubyte.gz"),
    )


def balanced_subset_indices(labels: np.ndarray, size: int, seed: int) -> np.ndarray:
    """Identical subset-selection algorithm to the Noir-driving harness."""
    if size > len(labels) or size < BATCH_SIZE:
        raise ValueError("Subset size must be >= batch size and <= dataset size")
    rng = np.random.default_rng(seed)
    per_class = [size // OUTPUT_SIZE + (c < size % OUTPUT_SIZE)
                 for c in range(OUTPUT_SIZE)]
    chunks = []
    for cls, take in enumerate(per_class):
        candidates = np.flatnonzero(labels == cls)
        if len(candidates) < take:
            raise ValueError(f"Class {cls} has insufficient examples")
        chunks.append(rng.choice(candidates, size=take, replace=False))
    indices = np.concatenate(chunks)
    rng.shuffle(indices)
    return indices


def cosine_learning_rate(step: int, total_steps: int,
                         start: float, end: float) -> float:
    """Start at the first update, reach end at the last update."""
    if not (total_steps >= 1 and 0 <= step < total_steps):
        raise ValueError("Invalid cosine schedule step or duration")
    if step == 0:
        return start
    if step == total_steps - 1:
        return end
    progress = step / (total_steps - 1)
    return end + 0.5 * (start - end) * (1.0 + math.cos(math.pi * progress))


def initial_parameters(seed: int) -> dict[str, np.ndarray]:
    """Use the original NumPy He draws without SSFP integer quantization.

    The original float32 samples are retained and cast to float64 for training.
    No fixed-point restriction or post-update precision reset is applied.
    """
    rng = np.random.default_rng(seed)
    values = {
        "W1": rng.standard_normal((INPUT_SIZE, HIDDEN_SIZE_1)).astype(np.float32)
        * np.float32(np.sqrt(2.0 / INPUT_SIZE)),
        "W2": rng.standard_normal((HIDDEN_SIZE_1, HIDDEN_SIZE_2)).astype(np.float32)
        * np.float32(np.sqrt(2.0 / HIDDEN_SIZE_1)),
        "W3": rng.standard_normal((HIDDEN_SIZE_2, OUTPUT_SIZE)).astype(np.float32)
        * np.float32(np.sqrt(2.0 / HIDDEN_SIZE_2)),
        "b1": np.zeros((1, HIDDEN_SIZE_1), dtype=np.float32),
        "b2": np.zeros((1, HIDDEN_SIZE_2), dtype=np.float32),
        "b3": np.zeros((1, OUTPUT_SIZE), dtype=np.float32),
    }
    return {name: values[name].astype(np.float64) for name, _ in PARAMETERS}


class FCNN(nn.Module):
    """Keep the same W1/W2/W3 orientation as the Noir and NumPy code."""

    def __init__(self, initial: dict[str, np.ndarray]):
        super().__init__()
        for name, shape in PARAMETERS:
            array = np.ascontiguousarray(initial[name], dtype=np.float64)
            if array.shape != shape:
                raise ValueError(f"{name} expected shape {shape}, got {array.shape}")
            setattr(self, name, nn.Parameter(torch.from_numpy(array.copy())))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = torch.relu(x @ self.W1 + self.b1)
        x = torch.relu(x @ self.W2 + self.b2)
        return x @ self.W3 + self.b3  # logits; cross_entropy applies log-softmax


def numpy_probabilities(model: FCNN, pixels: np.ndarray, chunk: int = 512) -> np.ndarray:
    """Same float64 inference used to evaluate the SSFP-trained weights."""
    p = {name: getattr(model, name).detach().cpu().numpy()
         for name, _ in PARAMETERS}
    result = np.empty((len(pixels), OUTPUT_SIZE), dtype=np.float64)
    for start in range(0, len(pixels), chunk):
        x = pixels[start:start + chunk].astype(np.float64) / 256.0
        a1 = np.maximum(x @ p["W1"] + p["b1"], 0.0)
        a2 = np.maximum(a1 @ p["W2"] + p["b2"], 0.0)
        logits = a2 @ p["W3"] + p["b3"]
        logits -= logits.max(axis=1, keepdims=True)
        exp_logits = np.exp(logits)
        result[start:start + len(x)] = exp_logits / exp_logits.sum(axis=1, keepdims=True)
    return result


def cross_entropy_numpy(prob: np.ndarray, labels: np.ndarray) -> float:
    correct = np.clip(prob[np.arange(len(labels)), labels.astype(int)], 1e-12, 1.0)
    return float(-np.log(correct).mean())


def classification_metrics(prob: np.ndarray, labels: np.ndarray) -> dict[str, float]:
    """Same class-wise definition and zero-division handling as Noir harness."""
    predictions = prob.argmax(axis=1)
    cm = np.zeros((OUTPUT_SIZE, OUTPUT_SIZE), dtype=np.int64)
    np.add.at(cm, (labels.astype(int), predictions), 1)
    tp = np.diag(cm).astype(np.float64)
    predicted = cm.sum(axis=0).astype(np.float64)
    actual = cm.sum(axis=1).astype(np.float64)
    precision = np.divide(tp, predicted, out=np.zeros(OUTPUT_SIZE), where=predicted > 0)
    recall = np.divide(tp, actual, out=np.zeros(OUTPUT_SIZE), where=actual > 0)
    f1 = np.divide(2 * precision * recall, precision + recall,
                   out=np.zeros(OUTPUT_SIZE), where=(precision + recall) > 0)
    return {
        "accuracy": float((predictions == labels).mean()),
        "precision_macro": float(precision.mean()),
        "recall_macro": float(recall.mean()),
        "f1_macro": float(f1.mean()),
    }


def append_metrics(path: Path, row: dict) -> None:
    is_new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=METRIC_COLUMNS)
        if is_new:
            writer.writeheader()
        writer.writerow(row)


def read_metrics(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="", encoding="utf-8") as handle:
        reader = csv.DictReader(handle)
        if reader.fieldnames != list(METRIC_COLUMNS):
            raise RuntimeError(f"Incompatible metrics CSV schema: {path}")
        rows = list(reader)
    if [int(r["step"]) for r in rows] != list(range(1, len(rows) + 1)):
        raise RuntimeError("metrics.csv has missing, duplicated, or unordered steps")
    return rows


def reconcile_metrics(path: Path, completed_steps: int) -> None:
    rows = read_metrics(path)
    if len(rows) < completed_steps:
        raise RuntimeError("Checkpoint is ahead of metrics CSV")
    if len(rows) > completed_steps:
        tmp = path.with_suffix(".csv.tmp")
        with tmp.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=METRIC_COLUMNS)
            writer.writeheader()
            writer.writerows(rows[:completed_steps])
        os.replace(tmp, path)
        print(f"Removed {len(rows) - completed_steps} uncheckpointed metrics rows")


def write_epoch_summary(metrics_path: Path, summary_path: Path,
                        steps_per_epoch: int) -> None:
    rows = read_metrics(metrics_path)
    groups: dict[int, list[dict]] = {}
    for row in rows:
        groups.setdefault(int(row["epoch"]), []).append(row)
    tmp = summary_path.with_suffix(".csv.tmp")
    with tmp.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=SUMMARY_COLUMNS)
        writer.writeheader()
        for epoch, group in sorted(groups.items()):
            if len(group) != steps_per_epoch:
                continue  # Report completed epochs only.
            last = group[-1]
            writer.writerow({
                "epoch": epoch,
                "mean_torch_loss_pre": f"{np.mean([float(r['torch_loss_pre']) for r in group]):.7f}",
                "final_test_accuracy": last["test_accuracy"],
                "peak_test_accuracy": f"{max(float(r['test_accuracy']) for r in group):.6f}",
                "final_test_precision_macro": last["test_precision_macro"],
                "final_test_recall_macro": last["test_recall_macro"],
                "final_test_f1_macro": last["test_f1_macro"],
            })
    os.replace(tmp, summary_path)


def save_checkpoint(path: Path, model: FCNN, optimizer: torch.optim.Optimizer,
                    next_step: int, config: dict, subset_sha256: str) -> None:
    tmp = path.with_suffix(".pt.tmp")
    torch.save({
        "next_step": next_step,
        "config": config,
        "subset_sha256": subset_sha256,
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
    }, tmp)
    os.replace(tmp, path)


def self_test() -> None:
    init = initial_parameters(42)
    assert [init[name].shape for name, _ in PARAMETERS] == [s for _, s in PARAMETERS]
    assert np.any(init["W2"] * 65536 != np.rint(init["W2"] * 65536))
    assert cosine_learning_rate(0, 3, 0.1, 0.01) == 0.1
    assert math.isclose(cosine_learning_rate(1, 3, 0.1, 0.01), 0.055)
    assert cosine_learning_rate(2, 3, 0.1, 0.01) == 0.01
    model = FCNN(init)
    x_raw = np.arange(BATCH_SIZE * INPUT_SIZE, dtype=np.uint32).reshape(BATCH_SIZE, INPUT_SIZE) % 256
    x_raw = x_raw.astype(np.uint8)
    y = torch.tensor(np.arange(BATCH_SIZE) % 10, dtype=torch.long)
    with torch.no_grad():
        torch_prob = F.softmax(model(torch.from_numpy(x_raw.astype(np.float64) / 256.0)), dim=1).numpy()
    np.testing.assert_allclose(torch_prob, numpy_probabilities(model, x_raw), rtol=1e-12, atol=1e-13)
    opt = torch.optim.SGD(model.parameters(), lr=0.1, momentum=0, weight_decay=0)
    logits = model(torch.from_numpy(x_raw.astype(np.float64) / 256.0))
    loss = F.cross_entropy(logits, y, reduction="mean")
    opt.zero_grad(set_to_none=True)
    loss.backward()
    opt.step()
    assert np.isfinite(loss.item())
    print("Self-test passed: unquantized He initialization, full-precision cosine LR, "
          "NumPy/PyTorch inference agreement, and one SGD update")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--mnist-dir", type=Path, help="Directory with the four MNIST IDX .gz files")
    ap.add_argument("--workdir", type=Path, default=Path("pytorch_training"))
    ap.add_argument("--train-samples", type=int, default=DEFAULT_TRAIN_SAMPLES)
    ap.add_argument("--test-samples", type=int, default=DEFAULT_TEST_SAMPLES)
    ap.add_argument("--epochs", type=int, default=DEFAULT_EPOCHS)
    ap.add_argument("--lr-start", type=float, default=DEFAULT_LR_START)
    ap.add_argument("--lr-end", type=float, default=DEFAULT_LR_END)
    ap.add_argument("--model-seed", type=int, default=42)
    ap.add_argument("--subset-seed", type=int, default=42)
    ap.add_argument("--shuffle-seed", type=int, default=42)
    ap.add_argument("--device", default="cpu", help="PyTorch device; CPU recommended for reproducibility")
    ap.add_argument("--threads", type=int, default=None, help="Optional PyTorch CPU thread count")
    ap.add_argument("--max-steps", type=int, default=None, help="Run only this many NEW updates")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()

    if args.threads is not None:
        if args.threads < 1:
            ap.error("--threads must be positive")
        torch.set_num_threads(args.threads)
    if args.self_test:
        self_test()
        return
    if args.mnist_dir is None:
        ap.error("--mnist-dir is required")
    if (args.train_samples < BATCH_SIZE or args.train_samples % BATCH_SIZE
            or args.test_samples < BATCH_SIZE or args.test_samples % BATCH_SIZE):
        ap.error(f"Sample counts must be multiples of batch size {BATCH_SIZE}")
    if args.epochs < 1:
        ap.error("Epochs must be positive")
    if args.max_steps is not None and args.max_steps < 1:
        ap.error("--max-steps must be positive")
    if not (math.isfinite(args.lr_start) and math.isfinite(args.lr_end)
            and 0 < args.lr_end <= args.lr_start):
        ap.error("Learning rates must satisfy 0 < lr_end <= lr_start")

    device = torch.device(args.device)
    workdir = args.workdir.expanduser().resolve()
    workdir.mkdir(parents=True, exist_ok=True)
    x_train_all, y_train_all, x_test_all, y_test_all = load_mnist(args.mnist_dir)
    train_idx = balanced_subset_indices(y_train_all, args.train_samples, args.subset_seed)
    test_idx = balanced_subset_indices(y_test_all, args.test_samples, args.subset_seed + 1)
    x_train, y_train = x_train_all[train_idx], y_train_all[train_idx]
    x_test, y_test = x_test_all[test_idx], y_test_all[test_idx]

    digest = hashlib.sha256()
    for array in (train_idx, test_idx, x_train, y_train, x_test, y_test):
        digest.update(array.tobytes())
    subset_sha256 = digest.hexdigest()
    steps_per_epoch = args.train_samples // BATCH_SIZE
    total_steps = steps_per_epoch * args.epochs
    config = {
        "architecture": [784, 64, 32, 10], "batch_size": BATCH_SIZE,
        "train_samples": args.train_samples, "test_samples": args.test_samples,
        "epochs": args.epochs, "lr_start": args.lr_start, "lr_end": args.lr_end,
        "model_seed": args.model_seed,
        "subset_seed": args.subset_seed, "shuffle_seed": args.shuffle_seed,
        "device": str(device), "dtype": "float64",
        "quantization": "none",
    }
    model = FCNN(initial_parameters(args.model_seed)).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=args.lr_start,
                                momentum=0, weight_decay=0)
    checkpoint_path = workdir / "checkpoint.pt"
    metrics_path = workdir / "metrics.csv"
    summary_path = workdir / "epoch_summary.csv"
    next_step = 0
    if args.resume:
        if not checkpoint_path.exists():
            ap.error(f"No checkpoint found at {checkpoint_path}")
        # Only load locally created/trusted checkpoint files.
        ckpt = torch.load(checkpoint_path, map_location=device, weights_only=True)
        if ckpt["config"] != config or ckpt["subset_sha256"] != subset_sha256:
            raise ValueError("Checkpoint configuration or MNIST subset differs")
        model.load_state_dict(ckpt["model"])
        optimizer.load_state_dict(ckpt["optimizer"])
        next_step = int(ckpt["next_step"])
        reconcile_metrics(metrics_path, next_step)
    elif checkpoint_path.exists() or metrics_path.exists():
        ap.error(f"Existing run in {workdir}; use --resume or change --workdir")

    print(f"Network: 784->64->32->10; parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"MNIST: train={len(x_train)}, test={len(x_test)}, batch={BATCH_SIZE}; "
          f"{steps_per_epoch} updates/epoch, {total_steps} total")
    print(f"Cosine LR: {args.lr_start:g} -> {args.lr_end:g}; "
          "no initial SSFP quantization and no LR truncation")
    print(f"PyTorch: {torch.__version__}; device={device}; dtype=float64; "
          "plain SGD, no momentum, no weight decay")

    end_step = min(total_steps, next_step + args.max_steps) if args.max_steps else total_steps
    current_epoch, current_order = None, None
    for step in range(next_step, end_step):
        epoch, batch_index = divmod(step, steps_per_epoch)
        if current_epoch != epoch:
            current_order = np.random.default_rng(args.shuffle_seed + epoch).permutation(args.train_samples)
            current_epoch = epoch
        selected = current_order[batch_index * BATCH_SIZE:(batch_index + 1) * BATCH_SIZE]
        batch_pixels, batch_labels = x_train[selected], y_train[selected]

        lr_requested = cosine_learning_rate(step, total_steps, args.lr_start, args.lr_end)
        lr_effective = lr_requested
        optimizer.param_groups[0]["lr"] = lr_effective

        numpy_pre = cross_entropy_numpy(numpy_probabilities(model, batch_pixels), batch_labels)
        inputs = torch.from_numpy(batch_pixels.astype(np.float64) / 256.0).to(device)
        targets = torch.from_numpy(batch_labels.astype(np.int64)).to(device)
        start = time.perf_counter()
        optimizer.zero_grad(set_to_none=True)
        loss = F.cross_entropy(model(inputs), targets, reduction="mean")
        torch_loss_pre = float(loss.detach().item())
        loss.backward()
        optimizer.step()
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed = time.perf_counter() - start

        numpy_post = cross_entropy_numpy(numpy_probabilities(model, batch_pixels), batch_labels)
        train_scores = classification_metrics(numpy_probabilities(model, x_train), y_train)
        test_prob = numpy_probabilities(model, x_test)
        test_scores = classification_metrics(test_prob, y_test)
        val_loss = cross_entropy_numpy(test_prob, y_test)
        row = {
            "step": step + 1, "epoch": epoch + 1, "batch": batch_index + 1,
            "elapsed_s": round(elapsed, 6),
            "torch_loss_pre": round(torch_loss_pre, 7),
            "numpy_loss_pre": round(numpy_pre, 7),
            "numpy_loss_post": round(numpy_post, 7),
            "validation_loss": round(val_loss, 7),
            "learning_rate_requested": lr_requested,
            "learning_rate": lr_effective,
            **{f"train_{k}": round(v, 6) for k, v in train_scores.items()},
            **{f"test_{k}": round(v, 6) for k, v in test_scores.items()},
        }
        append_metrics(metrics_path, row)
        # Checkpoint after writing the row, so a crash can safely replay that step.
        save_checkpoint(checkpoint_path, model, optimizer, step + 1, config, subset_sha256)
        print(f"epoch {epoch + 1}/{args.epochs} batch {batch_index + 1}/{steps_per_epoch} "
              f"| LR {lr_effective:.7f} | torch CE(pre) {torch_loss_pre:.5f} "
              f"| NumPy CE {numpy_pre:.5f}->{numpy_post:.5f} "
              f"| val loss {val_loss:.5f} | train acc {train_scores['accuracy']:.1%} "
              f"| test acc {test_scores['accuracy']:.1%} | update {elapsed:.3f}s", flush=True)
        if batch_index == steps_per_epoch - 1:
            write_epoch_summary(metrics_path, summary_path, steps_per_epoch)
            print(f"  epoch {epoch + 1}: test macro P={test_scores['precision_macro']:.3f}, "
                  f"R={test_scores['recall_macro']:.3f}, F1={test_scores['f1_macro']:.3f}",
                  flush=True)

    write_epoch_summary(metrics_path, summary_path, steps_per_epoch)
    print(f"Completed {end_step}/{total_steps} updates. "
          f"Metrics: {metrics_path}; epoch summary: {summary_path}; checkpoint: {checkpoint_path}")


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, ValueError, OSError) as exc:
        raise SystemExit(f"ERROR: {exc}") from exc
