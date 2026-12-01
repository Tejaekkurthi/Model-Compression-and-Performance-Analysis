import csv
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import numpy as np

import lab10_starter as S

from baseline import save_csv
from quantize import quantize_model
from prune import measure_latency


# Experiment configuration

SEEDS = [0, 1, 2]

RESULTS = Path("results")
MODELS = Path("models")

RESULTS.mkdir(exist_ok=True)
MODELS.mkdir(exist_ok=True)

torch.set_num_threads(1)
torch.backends.quantized.engine = "onednn"

CONFIGURATION = "Combined_64_INT8"


# Verify the combined model

def verify_combined():

    _, _, Xte, yte = S.load_digits_split(0)

    S.set_seed(0)

    pruned_model = torch.load(
        MODELS / "pruned_64_seed0.pt",
        weights_only=False
    )

    pruned_model.eval()

    combined_model = quantize_model(pruned_model)

    print(
        "Quantization backend:",
        torch.backends.quantized.engine
    )

    print("\nCombined model:")
    print(combined_model)

    quantized_layers = 0

    for name, layer in combined_model.named_modules():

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

    assert quantized_layers == 3

    with torch.no_grad():

        output = combined_model(Xte[:1])

    assert output.shape == (1, 10)

    pruned_accuracy = S.accuracy(
        pruned_model, Xte, yte
    )

    combined_accuracy = S.accuracy(
        combined_model, Xte, yte
    )

    pruned_size = S.size_kb(pruned_model)
    combined_size = S.size_kb(combined_model)

    print("\nVerification results")

    print(f"Pruned accuracy: {pruned_accuracy:.4f}")
    print(f"Combined accuracy: {combined_accuracy:.4f}")
    print(f"Pruned size: {pruned_size:.2f} KB")
    print(f"Combined size: {combined_size:.2f} KB")
    print("Output shape:", output.shape)

    print("Combined model verification passed")


# Run combined pruning and quantization experiments

def main():

    start_time = time.perf_counter()

    _, _, Xte, yte = S.load_digits_split(0)

    accuracy_rows = []
    layer_rows = []

    print(
        "Quantization backend:",
        torch.backends.quantized.engine
    )

    for seed in SEEDS:

        print(f"\nCombined model: Seed {seed}")

        S.set_seed(seed)

        baseline_model = torch.load(
            MODELS / f"baseline_seed{seed}.pt",
            weights_only=False
        )

        pruned_model = torch.load(
            MODELS / f"pruned_64_seed{seed}.pt",
            weights_only=False
        )

        baseline_model.eval()
        pruned_model.eval()

        baseline_accuracy = S.accuracy(
            baseline_model, Xte, yte
        )

        pruned_accuracy = S.accuracy(
            pruned_model, Xte, yte
        )

        quantization_start = time.perf_counter()

        combined_model = quantize_model(pruned_model)

        quantization_time = (
            time.perf_counter() - quantization_start
        )

        combined_accuracy = S.accuracy(
            combined_model, Xte, yte
        )

        change_from_pruned = (
            combined_accuracy - pruned_accuracy
        )

        change_from_baseline = (
            combined_accuracy - baseline_accuracy
        )

        print(f"Baseline accuracy: {baseline_accuracy:.4f}")
        print(f"Pruned accuracy: {pruned_accuracy:.4f}")
        print(f"Combined accuracy: {combined_accuracy:.4f}")

        print(
            f"Change from pruned: "
            f"{change_from_pruned * 100:.4f} pp"
        )

        print(
            f"Change from baseline: "
            f"{change_from_baseline * 100:.4f} pp"
        )

        print(
            f"Quantization time: "
            f"{quantization_time:.4f} seconds"
        )

        accuracy_rows.append({
            "configuration": CONFIGURATION,
            "width": 64,
            "seed": seed,
            "baseline_accuracy": baseline_accuracy,
            "pruned_accuracy": pruned_accuracy,
            "accuracy": combined_accuracy,
            "change_from_pruned": change_from_pruned,
            "change_from_baseline": change_from_baseline,
            "quantization_time_seconds": quantization_time
        })

        quantized_layers = 0

        for name, layer in combined_model.named_modules():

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
                    "configuration": CONFIGURATION,
                    "seed": seed,
                    "layer": name,
                    "weight_dtype": str(weight.dtype),
                    "weight_shape": str(tuple(weight.shape)),
                    "is_quantized": weight.is_quantized
                })

        assert quantized_layers == 3

        torch.save(
            combined_model,
            MODELS / f"combined_64_int8_seed{seed}.pt"
        )

    save_csv(
        RESULTS / "combined_accuracy.csv",
        accuracy_rows
    )

    save_csv(
        RESULTS / "combined_layers.csv",
        layer_rows
    )

    # Cost measurements using seed 0

    model = torch.load(
        MODELS / "combined_64_int8_seed0.pt",
        weights_only=False
    )

    model.eval()

    size = S.size_kb(model)

    memory = S.peak_memory_mb(
        model,
        batch=256
    )

    print("\nCombined model cost measurements")

    print(f"Size on disk: {size:.2f} KB")
    print(f"Extra memory: {memory:.2f} MB")

    cost_rows = [{
        "configuration": CONFIGURATION,
        "seed": 0,
        "size_kb": size,
        "extra_memory_mb": memory,
        "memory_batch_size": 256
    }]

    save_csv(
        RESULTS / "combined_cost.csv",
        cost_rows
    )

    latency_rows = measure_latency(
        model,
        Xte,
        CONFIGURATION,
        session=1
    )

    save_csv(
        RESULTS / "combined_latency.csv",
        latency_rows
    )

    total_time = time.perf_counter() - start_time

    print(f"\nTotal runtime: {total_time:.2f} seconds")

    print("Combined model results saved successfully.")


# Repeat timing measurements

def repeat_timing():

    _, _, Xte, _ = S.load_digits_split(0)

    model = torch.load(
        MODELS / "combined_64_int8_seed0.pt",
        weights_only=False
    )

    model.eval()

    latency_rows = measure_latency(
        model,
        Xte,
        CONFIGURATION,
        session=2
    )

    save_csv(
        RESULTS / "combined_latency.csv",
        latency_rows,
        append=True
    )

    print("Second timing session saved successfully.")


# Read saved experimental results

def read_csv(path):

    with open(path, "r", newline="") as file:

        return list(csv.DictReader(file))


# Generate the final comparison table

def build_comparison_table():

    accuracy_rows = []
    cost_rows = []
    latency_rows = []

    prefixes = [
        "baseline",
        "quantized",
        "pruning",
        "combined"
    ]

    for prefix in prefixes:

        accuracy_rows.extend(
            read_csv(
                RESULTS / f"{prefix}_accuracy.csv"
            )
        )

        cost_rows.extend(
            read_csv(
                RESULTS / f"{prefix}_cost.csv"
            )
        )

        latency_rows.extend(
            read_csv(
                RESULTS / f"{prefix}_latency.csv"
            )
        )

    configurations = [
        "Baseline",
        "Quantized",
        "Pruned_256",
        "Pruned_128",
        "Pruned_64",
        "Combined_64_INT8",
        "Unpruned_Control"
    ]

    table_rows = []

    for configuration in configurations:

        accuracies = [
            row for row in accuracy_rows
            if row["configuration"] == configuration
        ]

        accuracies.sort(
            key=lambda row: int(row["seed"])
        )

        assert len(accuracies) == 3

        assert [
            int(row["seed"]) for row in accuracies
        ] == SEEDS

        seed_accuracies = [
            float(row["accuracy"])
            for row in accuracies
        ]

        costs = [
            row for row in cost_rows
            if row["configuration"] == configuration
        ]

        assert len(costs) == 1

        cost = costs[0]

        assert int(cost["seed"]) == 0
        assert int(cost["memory_batch_size"]) == 256

        timings = [
            row for row in latency_rows
            if row["configuration"] == configuration
        ]

        assert len(timings) == 4

        result = {
            "configuration": configuration,
            "accuracy_seed0": seed_accuracies[0],
            "accuracy_seed1": seed_accuracies[1],
            "accuracy_seed2": seed_accuracies[2],
            "mean_accuracy": float(
                np.mean(seed_accuracies)
            ),
            "min_accuracy": min(seed_accuracies),
            "max_accuracy": max(seed_accuracies),
            "size_kb": float(cost["size_kb"]),
            "extra_memory_mb": float(
                cost["extra_memory_mb"]
            )
        }

        for batch in [1, 32]:

            batch_timings = [
                row for row in timings
                if int(row["batch_size"]) == batch
            ]

            batch_timings.sort(
                key=lambda row: int(row["session"])
            )

            assert len(batch_timings) == 2

            assert [
                int(row["session"])
                for row in batch_timings
            ] == [1, 2]

            for row in batch_timings:

                assert int(row["threads"]) == 1
                assert int(row["seed"]) == 0

            for metric in ["p50", "p95"]:

                first = float(
                    batch_timings[0][f"{metric}_ms"]
                )

                second = float(
                    batch_timings[1][f"{metric}_ms"]
                )

                result[
                    f"batch{batch}_{metric}_session1_ms"
                ] = first

                result[
                    f"batch{batch}_{metric}_session2_ms"
                ] = second

                result[
                    f"batch{batch}_{metric}_mean_ms"
                ] = (first + second) / 2

                result[
                    f"batch{batch}_{metric}_variation_ms"
                ] = abs(first - second)

        table_rows.append(result)

    assert len(table_rows) == 7

    save_csv(
        RESULTS / "final_comparison.csv",
        table_rows
    )

    print("\nFinal comparison table")

    print("-" * 85)

    print(
        f"{'Configuration':<22}"
        f"{'Accuracy':>12}"
        f"{'Size KB':>12}"
        f"{'Memory MB':>12}"
        f"{'B1 P50':>12}"
        f"{'B32 P50':>12}"
    )

    print("-" * 85)

    for row in table_rows:

        print(
            f"{row['configuration']:<22}"
            f"{row['mean_accuracy'] * 100:>11.2f}%"
            f"{row['size_kb']:>12.2f}"
            f"{row['extra_memory_mb']:>12.2f}"
            f"{row['batch1_p50_mean_ms']:>12.4f}"
            f"{row['batch32_p50_mean_ms']:>12.4f}"
        )

    print("-" * 85)

    print(
        "\nFinal comparison saved to "
        "results/final_comparison.csv"
    )

    return table_rows


# Apply the predetermined decision rule

def apply_decision_rule(table_rows):

    decision_rows = []

    for i in range(len(table_rows)):

        for j in range(i + 1, len(table_rows)):

            first = table_rows[i]
            second = table_rows[j]

            name1 = first["configuration"]
            name2 = second["configuration"]

            # Accuracy comparison

            accuracy_difference = (
                second["mean_accuracy"]
                - first["mean_accuracy"]
            )

            if (
                second["min_accuracy"]
                > first["max_accuracy"]
            ):

                accuracy_result = "Higher"

            elif (
                second["max_accuracy"]
                < first["min_accuracy"]
            ):

                accuracy_result = "Lower"

            else:

                accuracy_result = "Inconclusive"

            result = {
                "configuration_1": name1,
                "configuration_2": name2,
                "accuracy_difference_pp":
                    accuracy_difference * 100,
                "accuracy_result": accuracy_result
            }

            # Model size comparison

            size_difference = (
                second["size_kb"]
                - first["size_kb"]
            )

            result["size_difference_kb"] = (
                size_difference
            )

            if size_difference < 0:

                result["size_result"] = "Smaller"

            elif size_difference > 0:

                result["size_result"] = "Larger"

            else:

                result["size_result"] = "Same"

            # Extra memory comparison

            memory_difference = (
                second["extra_memory_mb"]
                - first["extra_memory_mb"]
            )

            result["memory_difference_mb"] = (
                memory_difference
            )

            if abs(memory_difference) < 1.0:

                result["memory_result"] = "Inconclusive"

            elif memory_difference < 0:

                result["memory_result"] = "Lower"

            else:

                result["memory_result"] = "Higher"

            # Latency comparisons

            for batch in [1, 32]:

                for metric in ["p50", "p95"]:

                    prefix = f"batch{batch}_{metric}"

                    first_mean = first[
                        f"{prefix}_mean_ms"
                    ]

                    second_mean = second[
                        f"{prefix}_mean_ms"
                    ]

                    difference = (
                        second_mean - first_mean
                    )

                    threshold = max(
                        first[f"{prefix}_variation_ms"],
                        second[f"{prefix}_variation_ms"]
                    )

                    if abs(difference) > threshold:

                        if difference < 0:

                            latency_result = "Faster"

                        else:

                            latency_result = "Slower"

                    else:

                        latency_result = "Inconclusive"

                    result[
                        f"{prefix}_difference_ms"
                    ] = difference

                    result[
                        f"{prefix}_threshold_ms"
                    ] = threshold

                    result[
                        f"{prefix}_result"
                    ] = latency_result

            decision_rows.append(result)

    assert len(decision_rows) == 21

    save_csv(
        RESULTS / "decision_rule_results.csv",
        decision_rows
    )

    print("\nDecision rule comparisons")

    for row in decision_rows:

        print(
            f"\n{row['configuration_2']} "
            f"vs {row['configuration_1']}"
        )

        print("Accuracy:", row["accuracy_result"])
        print("Size:", row["size_result"])
        print("Memory:", row["memory_result"])

        for batch in [1, 32]:

            for metric in ["p50", "p95"]:

                prefix = f"batch{batch}_{metric}"

                print(
                    f"Batch {batch} "
                    f"{metric.upper()}: "
                    f"{row[f'{prefix}_result']}"
                )

    print(
        "\nTotal pairwise comparisons:",
        len(decision_rows)
    )

    print(
        "Decision rule results saved successfully."
    )

    return decision_rows


# Generate accuracy-versus-latency figures

def generate_figures(table_rows):

    label_offsets = {
        "Baseline": (-10, 12),
        "Quantized": (-10, 12),
        "Pruned_256": (15, 18),
        "Pruned_128": (15, -12),
        "Pruned_64": (15, -18),
        "Combined_64_INT8": (10, 12),
        "Unpruned_Control": (10, 12)
    }

    for batch in [1, 32]:

        fig, ax = plt.subplots(figsize=(10, 6))

        for row in table_rows:

            name = row["configuration"]

            latency = row[
                f"batch{batch}_p50_mean_ms"
            ]

            accuracy = row["mean_accuracy"] * 100

            ax.scatter(latency, accuracy, s=60)

            offset = label_offsets[name]

            ax.annotate(
                name,
                (latency, accuracy),
                xytext=offset,
                textcoords="offset points",
                fontsize=9,
                ha="right" if offset[0] < 0 else "left",
                arrowprops={
                    "arrowstyle": "-",
                    "linewidth": 0.6
                }
            )

        ax.set_xlabel("Median inference latency (ms)")
        ax.set_ylabel("Mean test accuracy (%)")

        ax.set_title(
            f"Accuracy vs Median Latency (Batch {batch})"
        )

        ax.grid(True, alpha=0.25)

        ax.margins(x=0.15, y=0.20)

        fig.tight_layout()

        figure_path = (
            RESULTS
            / f"accuracy_vs_latency_batch{batch}.png"
        )

        fig.savefig(figure_path, dpi=150)

        plt.close(fig)

        print(f"Saved {figure_path}")


# Execute the selected operation

if __name__ == "__main__":

    if "--verify" in sys.argv:

        verify_combined()

    elif "--repeat-timing" in sys.argv:

        repeat_timing()

    elif "--build-table" in sys.argv:

        table_rows = build_comparison_table()

        apply_decision_rule(table_rows)

        generate_figures(table_rows)

    else:

        main()