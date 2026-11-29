"""Run a matched hardware-aware training experiment in IBM AIHWKit."""

import argparse
import csv
import hashlib
import io
import json
import os
import platform
import statistics
import sys
import time
import urllib.request
import zipfile
from collections import defaultdict
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path

import numpy as np
import torch
from aihwkit.inference.noise.reram import ReRamWan2022NoiseModel
from aihwkit.nn.conversion import convert_to_analog, convert_to_digital
from aihwkit.optim import AnalogAdam
from aihwkit.simulator.configs import TorchInferenceRPUConfig, WeightModifierType
from torch import nn
from torch.nn import functional as F

DATA_URL = "https://archive.ics.uci.edu/static/public/240/human+activity+recognition+using+smartphones.zip"
SHA256 = "c00b803081a5c797cd5e4b83700a9810b38d53d9d84e01917e090e1fdbc81031"
ARMS = ("ideal_training", "converter_aware", "noise_aware")
TIMES_S = (1, 86400, 172800)
MODEL_SEEDS = (11, 23, 47)
ARRAY_DRAWS = 12
BATCH = 128
WARM_EPOCHS = 18
FINE_EPOCHS = 10


def data(archive):
    if not archive.exists():
        archive.parent.mkdir(parents=True, exist_ok=True)
        temporary = archive.with_suffix(".part")
        urllib.request.urlretrieve(DATA_URL, temporary)
        with temporary.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != SHA256:
                raise ValueError("Downloaded archive failed the SHA-256 check")
        os.replace(temporary, archive)
    with archive.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != SHA256:
            raise ValueError("Unexpected dataset digest")
    with zipfile.ZipFile(archive) as outer:
        inner = io.BytesIO(outer.read("UCI HAR Dataset.zip"))
    splits = {}
    with zipfile.ZipFile(inner) as files:
        for split in ("train", "test"):
            tensors = []
            for key, dtype in (("X", np.float32), ("y", np.int64), ("subject", np.int64)):
                with files.open(f"UCI HAR Dataset/{split}/{key}_{split}.txt") as stream:
                    tensors.append(torch.from_numpy(np.loadtxt(stream, dtype=dtype)))
            tensors[1] -= 1
            splits[split] = tensors
    x_train, y_train, s_train = splits["train"]
    x_test, y_test, s_test = splits["test"]
    assert x_train.shape == (7352, 561) and x_test.shape == (2947, 561)
    assert len(y_train) == len(s_train) == len(x_train)
    assert len(y_test) == len(s_test) == len(x_test)
    assert set(s_train.tolist()).isdisjoint(s_test.tolist())
    assert set(y_train.tolist()) == set(y_test.tolist()) == set(range(6))
    return splits


def tile_config(arm):
    cfg = TorchInferenceRPUConfig()
    cfg.mapping.max_input_size = 256
    cfg.mapping.max_output_size = 256
    cfg.mapping.weight_scaling_omega = 1.0
    cfg.forward.is_perfect = arm == "ideal_training"
    cfg.forward.inp_res = 1 / (2**6 - 2)
    cfg.forward.out_res = 1 / (2**8 - 2)
    cfg.forward.out_noise = 0.0
    cfg.drift_compensation = None
    cfg.noise_model = ReRamWan2022NoiseModel(g_max=40.0)
    if arm == "noise_aware":
        cfg.modifier.type = WeightModifierType.ADD_NORMAL
        cfg.modifier.std_dev = 0.10
        cfg.modifier.rel_to_actual_wmax = True
    return cfg


def fit(model, x, y, optimizer, epochs, order_seed):
    model.train()
    order = torch.Generator().manual_seed(order_seed)
    for _ in range(epochs):
        for idx in torch.randperm(len(y), generator=order).split(BATCH):
            optimizer.zero_grad()
            loss = F.cross_entropy(model(x[idx]), y[idx])
            loss.backward()
            optimizer.step()


@torch.no_grad()
def metrics(model, x, y):
    model.eval()
    pred = torch.cat([model(batch).argmax(1) for batch in x.split(256)])
    matrix = torch.bincount(6 * y + pred, minlength=36).reshape(6, 6)
    correct = matrix.diag()
    f1 = 2 * correct / (matrix.sum(0) + matrix.sum(1)).clamp_min(1)
    return {
        "correct": int(correct.sum()),
        "windows": len(y),
        "accuracy": float(correct.sum()) / len(y),
        "macro_f1": f1.double().mean().item(),
        "confusion_true_by_predicted": json.dumps(matrix.tolist(), separators=(",", ":")),
    }


def summarize(records):
    by_seed = defaultdict(list)
    for row in records:
        by_seed[(row["arm"], row["evaluation"], row["seconds"], row["model_seed"])].append(row)
    across_seeds = defaultdict(list)
    for (arm, evaluation, seconds, seed), rows in by_seed.items():
        values = [row["accuracy"] for row in rows]
        across_seeds[(arm, evaluation, seconds)].append({
            "seed": seed,
            "accuracy": statistics.mean(values),
            "accuracy_sd_across_arrays": statistics.stdev(values) if len(values) > 1 else None,
            "macro_f1": statistics.mean(row["macro_f1"] for row in rows),
        })
    summaries = []
    for (arm, evaluation, seconds), stats in across_seeds.items():
        deviations = [s["accuracy_sd_across_arrays"] for s in stats if s["accuracy_sd_across_arrays"] is not None]
        acc = [s["accuracy"] for s in stats]
        summaries.append({
            "arm": arm, "evaluation": evaluation, "seconds": seconds,
            "accuracy_mean": statistics.mean(acc),
            "accuracy_sd_across_training_seeds": statistics.stdev(acc) if len(acc) > 1 else None,
            "mean_accuracy_sd_across_arrays": statistics.mean(deviations) if deviations else None,
            "macro_f1_mean": statistics.mean(s["macro_f1"] for s in stats),
            "training_seed_means": stats,
        })
    return summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, default=Path(".cache/uci-har.zip"))
    parser.add_argument("--out", type=Path, default=Path("results"))
    args = parser.parse_args()
    started = datetime.now(timezone.utc)
    start_clock = time.monotonic()
    torch.set_num_threads(2)
    torch.set_num_interop_threads(1)
    splits = data(args.archive)
    x, y, train_subjects = splits["train"]
    xt, yt, test_subjects = splits["test"]
    records = []
    args.out.mkdir(parents=True, exist_ok=True)
    for seed in MODEL_SEEDS:
        torch.manual_seed(seed)
        base = nn.Sequential(nn.Linear(561, 96), nn.ReLU(), nn.Linear(96, 6))
        fit(base, x, y, torch.optim.Adam(base.parameters(), lr=0.001), WARM_EPOCHS, seed)
        for arm in ARMS:
            torch.manual_seed(1000 + seed)
            trained = convert_to_analog(base, tile_config(arm))
            optimizer = AnalogAdam(trained.parameters(), lr=0.001)
            optimizer.regroup_param_groups(trained)
            fit(trained, x, y, optimizer, FINE_EPOCHS, seed + 1000)
            # Every arm is deployed from its own trained logical weights through
            # the exact same conversion path and evaluation configuration.
            logical = convert_to_digital(trained.eval())
            if seed == MODEL_SEEDS[0]:
                weights = {name: value.detach().numpy() for name, value in logical.state_dict().items()}
                np.savez_compressed(args.out / f"weights-seed{seed}-{arm}.npz", **weights)
            row = {"model_seed": seed, "arm": arm, "evaluation": "digital", "seconds": "", "draw": ""}
            records.append({**row, **metrics(logical, xt, yt)})
            deployment = convert_to_analog(logical, tile_config("converter_aware")).eval()
            tile_shapes = [(tile.in_size, tile.out_size) for tile in deployment.analog_tiles()]
            assert len(tile_shapes) == 4, tile_shapes
            row["evaluation"] = "converters_only"
            records.append({**row, **metrics(deployment, xt, yt)})
            for t_idx, seconds in enumerate(TIMES_S):
                for draw in range(ARRAY_DRAWS):
                    # The Wan model resamples the retention error around target
                    # conductance at each time. Pair the draws across training arms.
                    torch.manual_seed(100_000 * seed + 1000 * t_idx + draw)
                    deployment.program_analog_weights()
                    deployment.drift_analog_weights(seconds)
                    records.append({
                        "model_seed": seed, "arm": arm, "evaluation": "reram",
                        "seconds": seconds, "draw": draw, **metrics(deployment, xt, yt),
                    })
            print(f"Completed training seed {seed}, {arm}, {len(records)} total evaluations", flush=True)

    with (args.out / "evaluations.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=records[0])
        writer.writeheader()
        writer.writerows(records)
    audit = {
        "started_utc": started.isoformat(), "finished_utc": datetime.now(timezone.utc).isoformat(),
        "elapsed_seconds": time.monotonic() - start_clock, "platform": platform.platform(),
        "machine": platform.machine(), "python": sys.version.split()[0],
        "packages": {name: version(name) for name in ("aihwkit", "torch", "torchvision", "numpy")},
        "torch_threads": torch.get_num_threads(), "archive_sha256": SHA256,
        "benchmark_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "train_subjects": train_subjects.unique().tolist(), "test_subjects": test_subjects.unique().tolist(),
        "train_windows": len(y), "test_windows": len(yt), "test_class_counts": yt.bincount().tolist(),
        "model_parameters": sum(p.numel() for p in base.parameters()),
        "tile_sizes_input_by_output": tile_shapes, "model_seeds": MODEL_SEEDS,
        "array_draws_per_seed_time_arm": ARRAY_DRAWS, "evaluation_rows": len(records),
        "seconds_after_programming": TIMES_S, "pretrain_epochs": WARM_EPOCHS,
        "finetune_epochs": FINE_EPOCHS, "batch_size": BATCH,
        "deployment_config": str(tile_config("converter_aware")),
        "summary": summarize(records),
    }
    (args.out / "experiment.json").write_text(json.dumps(audit, indent=2) + "\n")


if __name__ == "__main__":
    main()
