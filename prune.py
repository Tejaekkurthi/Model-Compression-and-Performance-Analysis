import sys
import time
from pathlib import Path
from datetime import datetime

import torch
import torch.nn as nn

import lab10_starter as S
from baseline import train_model, save_csv


SEEDS = [0, 1, 2]
WIDTHS = [256, 128, 64]

FINE_TUNE_EPOCHS = 20
LEARNING_RATE = 0.003

RESULTS = Path("results")
MODELS = Path("models")

RESULTS.mkdir(exist_ok=True)
MODELS.mkdir(exist_ok=True)

torch.set_num_threads(1)

def build_pruned_model(width):

    return nn.Sequential(
        nn.Linear(64, width),
        nn.ReLU(),
        nn.Linear(width, width),
        nn.ReLU(),
        nn.Linear(width, 10)
    )

def select_neurons(weight, width):

    norms = torch.norm(
        weight,
        p=2,
        dim=1
    )

    indices = torch.topk(
        norms,
        k=width
    ).indices

    return indices.sort().values

def prune_model(model, width):

    model.eval()

    layer1 = model[0]
    layer2 = model[2]
    layer3 = model[4]

    keep1 = select_neurons(
        layer1.weight,
        width
    )

    keep2 = select_neurons(
        layer2.weight,
        width
    )

    pruned_model = build_pruned_model(width)

    with torch.no_grad():

        # First hidden layer
        pruned_model[0].weight.copy_(
            layer1.weight[keep1, :]
        )

        pruned_model[0].bias.copy_(
            layer1.bias[keep1]
        )

        # Second hidden layer
        pruned_model[2].weight.copy_(
            layer2.weight[keep2][:, keep1]
        )

        pruned_model[2].bias.copy_(
            layer2.bias[keep2]
        )

        # Output layer
        pruned_model[4].weight.copy_(
            layer3.weight[:, keep2]
        )

        pruned_model[4].bias.copy_(
            layer3.bias
        )

    return pruned_model.eval()

def verify_pruning():

    _, _, Xte, yte = S.load_digits_split(0)

    model = torch.load(
        MODELS / "baseline_seed0.pt",
        weights_only=False
    )

    model.eval()

    original_parameters = sum(
        p.numel() for p in model.parameters()
    )

    print("Original parameters:", original_parameters)

    for width in WIDTHS:

        S.set_seed(0)

        pruned = prune_model(model, width)

        parameters = sum(
            p.numel() for p in pruned.parameters()
        )

        expected_parameters = (
            width * width + 76 * width + 10
        )

        assert parameters == expected_parameters

        with torch.no_grad():
            output = pruned(Xte[:1])

        assert output.shape == (1, 10)

        reduction = (
            1 - parameters / original_parameters
        ) * 100

        accuracy = S.accuracy(pruned, Xte, yte)

        print(f"\nPruned width: {width}")

        print(
            "Layer 1 shape:",
            tuple(pruned[0].weight.shape)
        )

        print(
            "Layer 2 shape:",
            tuple(pruned[2].weight.shape)
        )

        print(
            "Layer 3 shape:",
            tuple(pruned[4].weight.shape)
        )

        print(f"Parameters: {parameters:,}")

        print(f"Parameter reduction: {reduction:.2f}%")

        print(f"Accuracy before fine-tuning: {accuracy:.4f}")

        print("Output shape:", output.shape)

        print("Verification passed")

def measure_latency(model, Xte, configuration, session):

    rows = []

    for batch in [1, 32]:

        p50, p95 = S.time_model(
            model,
            Xte[:batch],
            repeats=300,
            warmup=30,
            threads=1
        )

        rows.append({
            "configuration": configuration,
            "seed": 0,
            "session": session,
            "batch_size": batch,
            "threads": 1,
            "p50_ms": p50,
            "p95_ms": p95,
            "timestamp": datetime.now().isoformat()
        })

        print(
            f"{configuration}, Session {session}, "
            f"Batch {batch}: "
            f"p50 = {p50:.4f} ms, "
            f"p95 = {p95:.4f} ms"
        )

    return rows
def main():

    start_time = time.perf_counter()

    Xtr, ytr, Xte, yte = S.load_digits_split(0)

    accuracy_rows = []
    cost_rows = []
    latency_rows = []

    configurations = [
        ("Pruned_256", 256),
        ("Pruned_128", 128),
        ("Pruned_64", 64),
        ("Unpruned_Control", 1024)
    ]

    for configuration, width in configurations:

        print(f"\nConfiguration: {configuration}")

        for seed in SEEDS:

            print(f"\nSeed: {seed}")

            S.set_seed(seed)

            baseline_model = torch.load(
                MODELS / f"baseline_seed{seed}.pt",
                weights_only=False
            )

            baseline_model.eval()

            baseline_accuracy = S.accuracy(
                baseline_model, Xte, yte
            )

            if width == 1024:

                model = baseline_model

            else:

                model = prune_model(
                    baseline_model,
                    width
                )

            accuracy_before = S.accuracy(
                model, Xte, yte
            )

            parameters = sum(
                p.numel() for p in model.parameters()
            )

            expected_parameters = (
                width * width + 76 * width + 10
            )

            assert parameters == expected_parameters

            print(
                f"Baseline accuracy: "
                f"{baseline_accuracy:.4f}"
            )

            print(
                f"Accuracy before fine-tuning: "
                f"{accuracy_before:.4f}"
            )

            print(f"Parameters: {parameters:,}")

            # Reset seed so fine-tuning uses
            # the same shuffle sequence.
            S.set_seed(seed)

            training_start = time.perf_counter()

            model = train_model(
                model,
                Xtr,
                ytr,
                epochs=FINE_TUNE_EPOCHS,
                lr=LEARNING_RATE
            )

            training_time = (
                time.perf_counter() - training_start
            )

            accuracy_after = S.accuracy(
                model, Xte, yte
            )

            accuracy_change = (
                accuracy_after - baseline_accuracy
            )

            recovery = (
                accuracy_after - accuracy_before
            )

            print(
                f"Accuracy after fine-tuning: "
                f"{accuracy_after:.4f}"
            )

            print(
                f"Accuracy recovered: "
                f"{recovery * 100:.4f} pp"
            )

            print(
                f"Change from baseline: "
                f"{accuracy_change * 100:.4f} pp"
            )

            print(
                f"Fine-tuning time: "
                f"{training_time:.2f} seconds"
            )

            accuracy_rows.append({
                "configuration": configuration,
                "width": width,
                "seed": seed,
                "baseline_accuracy": baseline_accuracy,
                "accuracy_before_finetuning": accuracy_before,
                "accuracy": accuracy_after,
                "accuracy_recovery": recovery,
                "accuracy_change": accuracy_change,
                "parameters": parameters,
                "finetuning_epochs": FINE_TUNE_EPOCHS,
                "finetuning_time_seconds": training_time
            })

            model_path = (
                MODELS /
                f"{configuration.lower()}_seed{seed}.pt"
            )

            torch.save(model, model_path)

        # Measure costs using seed 0 only.

        model = torch.load(
            MODELS /
            f"{configuration.lower()}_seed0.pt",
            weights_only=False
        )

        model.eval()

        size = S.size_kb(model)

        memory = S.peak_memory_mb(
            model,
            batch=256
        )

        print(f"\n{configuration} cost measurements")

        print(f"Size on disk: {size:.2f} KB")

        print(f"Extra memory: {memory:.2f} MB")

        cost_rows.append({
            "configuration": configuration,
            "seed": 0,
            "size_kb": size,
            "extra_memory_mb": memory,
            "memory_batch_size": 256
        })

        latency_rows.extend(
            measure_latency(
                model,
                Xte,
                configuration,
                session=1
            )
        )

    save_csv(
        RESULTS / "pruning_accuracy.csv",
        accuracy_rows
    )

    save_csv(
        RESULTS / "pruning_cost.csv",
        cost_rows
    )

    save_csv(
        RESULTS / "pruning_latency.csv",
        latency_rows
    )

    total_time = time.perf_counter() - start_time

    print(f"\nTotal runtime: {total_time:.2f} seconds")

    print("Pruning results saved successfully.")

def repeat_timing():

    _, _, Xte, _ = S.load_digits_split(0)

    latency_rows = []

    configurations = [
        "Pruned_256",
        "Pruned_128",
        "Pruned_64",
        "Unpruned_Control"
    ]

    for configuration in configurations:

        model = torch.load(
            MODELS /
            f"{configuration.lower()}_seed0.pt",
            weights_only=False
        )

        model.eval()

        latency_rows.extend(
            measure_latency(
                model,
                Xte,
                configuration,
                session=2
            )
        )

    save_csv(
        RESULTS / "pruning_latency.csv",
        latency_rows,
        append=True
    )

    print("Second timing session saved successfully.")

if __name__ == "__main__":

    if "--verify" in sys.argv:

        verify_pruning()

    elif "--repeat-timing" in sys.argv:

        repeat_timing()

    else:

        main()