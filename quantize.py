import time
import sys
from datetime import datetime
from pathlib import Path

import torch
import torch.nn as nn
from torch.ao.quantization import quantize_dynamic

import lab10_starter as S
from baseline import save_csv


SEEDS = [0, 1, 2]

RESULTS = Path("results")
MODELS = Path("models")

RESULTS.mkdir(exist_ok=True)
MODELS.mkdir(exist_ok=True)

torch.set_num_threads(1)
torch.backends.quantized.engine = "onednn"


# Convert FP32 model to INT8
def quantize_model(model):

    model.eval()

    quantized_model = quantize_dynamic(
        model,
        {nn.Linear},
        dtype=torch.qint8
    )

    return quantized_model.eval()


# Calculate accuracy for each digit class
def class_accuracy(model, X, y):

    model.eval()

    with torch.no_grad():
        predictions = model(X).argmax(dim=1)

    scores = {}

    for digit in range(10):

        mask = y == digit

        scores[digit] = (
            predictions[mask] == y[mask]
        ).float().mean().item()

    return scores


# Measure inference latency
def measure_latency(model, Xte, session):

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
            "configuration": "Quantized",
            "seed": 0,
            "session": session,
            "batch_size": batch,
            "threads": 1,
            "p50_ms": p50,
            "p95_ms": p95,
            "timestamp": datetime.now().isoformat()
        })

        print(
            f"Session {session}, Batch {batch}: "
            f"p50 = {p50:.4f} ms, "
            f"p95 = {p95:.4f} ms"
        )

    return rows


def main():

    start_time = time.perf_counter()

    _, _, Xte, yte = S.load_digits_split(0)

    print("Testing shape:", Xte.shape)
    print(
        "Quantization backend:",
        torch.backends.quantized.engine
    )

    accuracy_rows = []
    class_rows = []
    layer_rows = []

    for seed in SEEDS:

        print(f"\nQuantizing baseline: Seed {seed}")

        baseline_model = torch.load(
            MODELS / f"baseline_seed{seed}.pt",
            weights_only=False
        )

        baseline_model.eval()

        baseline_accuracy = S.accuracy(
            baseline_model, Xte, yte
        )

        quantization_start = time.perf_counter()

        quantized_model = quantize_model(
            baseline_model
        )

        quantization_time = (
            time.perf_counter() - quantization_start
        )

        quantized_accuracy = S.accuracy(
            quantized_model, Xte, yte
        )

        accuracy_change = (
            quantized_accuracy - baseline_accuracy
        )

        print(
            f"Baseline accuracy: "
            f"{baseline_accuracy:.4f}"
        )

        print(
            f"Quantized accuracy: "
            f"{quantized_accuracy:.4f}"
        )

        print(
            f"Accuracy change: "
            f"{accuracy_change * 100:.4f} percentage points"
        )

        print(
            f"Quantization time: "
            f"{quantization_time:.4f} seconds"
        )

        accuracy_rows.append({
            "configuration": "Quantized",
            "seed": seed,
            "baseline_accuracy": baseline_accuracy,
            "accuracy": quantized_accuracy,
            "accuracy_change": accuracy_change,
            "quantization_time_seconds": quantization_time
        })

        # Verify real INT8 Linear weights
        print("\nQuantized Linear layers:")

        quantized_layers = 0

        for name, layer in quantized_model.named_modules():

            if isinstance(
                layer,
                torch.ao.nn.quantized.dynamic.Linear
            ):

                weight = layer.weight()

                assert weight.is_quantized
                assert weight.dtype == torch.qint8

                quantized_layers += 1

                print(
                    f"Layer {name}: "
                    f"dtype = {weight.dtype}, "
                    f"shape = {tuple(weight.shape)}"
                )

                layer_rows.append({
                    "seed": seed,
                    "layer": name,
                    "weight_dtype": str(weight.dtype),
                    "weight_shape": str(tuple(weight.shape)),
                    "is_quantized": weight.is_quantized
                })

        assert quantized_layers == 3

        # Compare accuracy for each digit
        baseline_classes = class_accuracy(
            baseline_model, Xte, yte
        )

        quantized_classes = class_accuracy(
            quantized_model, Xte, yte
        )

        print("\nPer-class accuracy:")

        for digit in range(10):

            baseline_score = baseline_classes[digit]
            quantized_score = quantized_classes[digit]

            change = quantized_score - baseline_score

            class_rows.append({
                "seed": seed,
                "digit": digit,
                "test_samples": int(
                    (yte == digit).sum().item()
                ),
                "baseline_accuracy": baseline_score,
                "quantized_accuracy": quantized_score,
                "accuracy_change": change
            })

            print(
                f"Digit {digit}: "
                f"FP32 = {baseline_score:.4f}, "
                f"INT8 = {quantized_score:.4f}, "
                f"Change = {change * 100:.4f} pp"
            )

        # Save quantized model
        torch.save(
            quantized_model,
            MODELS / f"quantized_seed{seed}.pt"
        )

    save_csv(
        RESULTS / "quantized_accuracy.csv",
        accuracy_rows
    )

    save_csv(
        RESULTS / "quantized_class_accuracy.csv",
        class_rows
    )

    save_csv(
        RESULTS / "quantized_layers.csv",
        layer_rows
    )

    # Cost measurements using seed 0
    model = torch.load(
        MODELS / "quantized_seed0.pt",
        weights_only=False
    )

    model.eval()

    size = S.size_kb(model)

    memory = S.peak_memory_mb(
        model,
        batch=256
    )

    print("\nQuantized model cost measurements")

    print(f"Size on disk: {size:.2f} KB")
    print(f"Extra memory: {memory:.2f} MB")

    cost_rows = [{
        "configuration": "Quantized",
        "seed": 0,
        "size_kb": size,
        "extra_memory_mb": memory,
        "memory_batch_size": 256
    }]

    save_csv(
        RESULTS / "quantized_cost.csv",
        cost_rows
    )

    # First latency session
    timing_rows = measure_latency(
        model, Xte, session=1
    )

    save_csv(
        RESULTS / "quantized_latency.csv",
        timing_rows
    )

    total_time = time.perf_counter() - start_time

    print(
        f"\nTotal runtime: "
        f"{total_time:.2f} seconds"
    )

    print("Quantization results saved successfully.")


# Second latency session
def repeat_timing():

    _, _, Xte, _ = S.load_digits_split(0)

    model = torch.load(
        MODELS / "quantized_seed0.pt",
        weights_only=False
    )

    model.eval()

    timing_rows = measure_latency(
        model, Xte, session=2
    )

    save_csv(
        RESULTS / "quantized_latency.csv",
        timing_rows,
        append=True
    )

    print("Second timing session saved successfully.")


if __name__ == "__main__":

    if "--repeat-timing" in sys.argv:
        repeat_timing()

    else:
        main()