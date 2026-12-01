import sys
from pathlib import Path
import csv
import torch
import numpy as np

import lab10_starter as S
import matplotlib.pyplot as plt

from baseline import save_csv

SEEDS = [0, 1, 2]

MODELS = Path("models")
RESULTS = Path("results")

RESULTS.mkdir(exist_ok=True)

torch.set_num_threads(1)
torch.backends.quantized.engine = "onednn"

def evaluate_slices(model, X, y):

    model.eval()

    with torch.no_grad():
        predictions = model(X).argmax(dim=1)

    rows = []

    for digit in range(10):

        mask = y == digit

        # Count the test samples for this digit
        total = mask.sum().item()

        # Count the correct predictions for this digit
        correct = (predictions[mask] == y[mask]).sum().item()

        accuracy = correct / total

        rows.append({
            "digit": digit,
            "test_samples": total,
            "correct_predictions": correct,
            "accuracy": accuracy
        })

    return rows

def verify_slices():

    _, _, Xte, yte = S.load_digits_split(0)

    model = torch.load(
        MODELS / "baseline_seed0.pt",
        weights_only=False
    )

    rows = evaluate_slices(model, Xte, yte)

    print("Baseline seed 0 - Per-class accuracy")
    print("-" * 55)

    for row in rows:

        print(
            f"Digit {row['digit']}: "
            f"{row['correct_predictions']}/"
            f"{row['test_samples']} correct, "
            f"Accuracy = {row['accuracy']:.4f}"
        )

    total_samples = sum(
        row["test_samples"] for row in rows
    )

    total_correct = sum(
        row["correct_predictions"] for row in rows
    )

    overall_accuracy = total_correct / total_samples

    starter_accuracy = S.accuracy(model, Xte, yte)

    print("\nTotal test samples:", total_samples)
    print("Total correct predictions:", total_correct)
    print(f"Calculated accuracy: {overall_accuracy:.6f}")
    print(f"Starter accuracy: {starter_accuracy:.6f}")

    assert len(rows) == 10
    assert total_samples == 359

    assert abs(
        overall_accuracy - starter_accuracy
    ) < 1e-6

    print("\nSlice evaluation verification passed.")


def main():

    _, _, Xte, yte = S.load_digits_split(0)

    all_rows = []

    for seed in SEEDS:

        S.set_seed(seed)

        baseline_model = torch.load(
            MODELS / f"baseline_seed{seed}.pt",
            weights_only=False
        )

        combined_model = torch.load(
            MODELS / f"combined_64_int8_seed{seed}.pt",
            weights_only=False
        )

        baseline_rows = evaluate_slices(
            baseline_model, Xte, yte
        )

        combined_rows = evaluate_slices(
            combined_model, Xte, yte
        )

        print(f"\nSeed {seed}")
        print("-" * 75)

        print(
            f"{'Digit':<8}"
            f"{'Samples':>10}"
            f"{'Baseline':>14}"
            f"{'Combined':>14}"
            f"{'Change (pp)':>16}"
        )

        for baseline_row, combined_row in zip(
            baseline_rows, combined_rows
        ):

            assert (
                baseline_row["digit"]
                == combined_row["digit"]
            )

            assert (
                baseline_row["test_samples"]
                == combined_row["test_samples"]
            )

            digit = baseline_row["digit"]

            baseline_accuracy = baseline_row["accuracy"]

            combined_accuracy = combined_row["accuracy"]

            accuracy_change = (
                combined_accuracy - baseline_accuracy
            )

            all_rows.append({
                "seed": seed,
                "digit": digit,
                "test_samples":
                    baseline_row["test_samples"],
                "baseline_correct":
                    baseline_row["correct_predictions"],
                "combined_correct":
                    combined_row["correct_predictions"],
                "baseline_accuracy": baseline_accuracy,
                "combined_accuracy": combined_accuracy,
                "accuracy_change": accuracy_change,
                "accuracy_change_pp":
                    accuracy_change * 100
            })

            print(
                f"{digit:<8}"
                f"{baseline_row['test_samples']:>10}"
                f"{baseline_accuracy * 100:>13.2f}%"
                f"{combined_accuracy * 100:>13.2f}%"
                f"{accuracy_change * 100:>16.4f}"
            )

        baseline_total = sum(
            row["correct_predictions"]
            for row in baseline_rows
        )

        combined_total = sum(
            row["correct_predictions"]
            for row in combined_rows
        )

        baseline_overall = baseline_total / len(yte)

        combined_overall = combined_total / len(yte)

        assert abs(
            baseline_overall
            - S.accuracy(baseline_model, Xte, yte)
        ) < 1e-6

        assert abs(
            combined_overall
            - S.accuracy(combined_model, Xte, yte)
        ) < 1e-6

        print(
            f"\nBaseline overall accuracy: "
            f"{baseline_overall:.6f}"
        )

        print(
            f"Combined overall accuracy: "
            f"{combined_overall:.6f}"
        )

        print(
            f"Overall change: "
            f"{(combined_overall - baseline_overall) * 100:.4f} pp"
        )

    assert len(all_rows) == 30

    save_csv(
        RESULTS / "slice_accuracy.csv",
        all_rows
    )

    print("\nTotal slice comparisons:", len(all_rows))

    print(
        "Per-class accuracy results saved successfully."
    )

def plot_slices(summary_rows):

    digits = np.arange(10)

    baseline_values = [
        row["baseline_mean"] * 100
        for row in summary_rows
    ]

    combined_values = [
        row["combined_mean"] * 100
        for row in summary_rows
    ]

    width = 0.35

    fig, ax = plt.subplots(figsize=(11, 6))

    ax.bar(
        digits - width / 2,
        baseline_values,
        width,
        label="Baseline"
    )

    ax.bar(
        digits + width / 2,
        combined_values,
        width,
        label="Combined 64 INT8"
    )

    ax.set_xlabel("Digit class")
    ax.set_ylabel("Mean test accuracy (%)")

    ax.set_title(
        "Per-Class Accuracy Before and After Compression"
    )

    ax.set_xticks(digits)

    ax.set_ylim(0, 105)

    ax.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, -0.12),
        ncol=2
    )

    ax.grid(
        axis="y",
        alpha=0.25
    )

    fig.tight_layout()

    figure_path = (
        RESULTS / "per_class_accuracy.png"
    )

    fig.savefig(
        figure_path,
        dpi=150
    )

    plt.close(fig)

    print(f"Saved {figure_path}")

def summarize_slices():

    with open(
        RESULTS / "slice_accuracy.csv",
        "r",
        newline=""
    ) as file:

        rows = list(csv.DictReader(file))

    assert len(rows) == 30

    summary_rows = []

    for digit in range(10):

        digit_rows = [
            row for row in rows
            if int(row["digit"]) == digit
        ]

        digit_rows.sort(
            key=lambda row: int(row["seed"])
        )

        assert len(digit_rows) == 3

        assert [
            int(row["seed"])
            for row in digit_rows
        ] == SEEDS

        baseline_values = [
            float(row["baseline_accuracy"])
            for row in digit_rows
        ]

        combined_values = [
            float(row["combined_accuracy"])
            for row in digit_rows
        ]

        baseline_mean = float(
            np.mean(baseline_values)
        )

        combined_mean = float(
            np.mean(combined_values)
        )

        change = combined_mean - baseline_mean

        summary_rows.append({
            "digit": digit,
            "test_samples": int(
                digit_rows[0]["test_samples"]
            ),
            "baseline_seed0": baseline_values[0],
            "baseline_seed1": baseline_values[1],
            "baseline_seed2": baseline_values[2],
            "combined_seed0": combined_values[0],
            "combined_seed1": combined_values[1],
            "combined_seed2": combined_values[2],
            "baseline_mean": baseline_mean,
            "combined_mean": combined_mean,
            "accuracy_change_pp": change * 100
        })

    assert len(summary_rows) == 10

    save_csv(
        RESULTS / "slice_summary.csv",
        summary_rows
    )

    print("\nMean per-class accuracy across three seeds")
    print("-" * 65)

    print(
        f"{'Digit':<8}"
        f"{'Samples':>10}"
        f"{'Baseline':>14}"
        f"{'Combined':>14}"
        f"{'Change (pp)':>16}"
    )

    for row in summary_rows:

        print(
            f"{row['digit']:<8}"
            f"{row['test_samples']:>10}"
            f"{row['baseline_mean'] * 100:>13.2f}%"
            f"{row['combined_mean'] * 100:>13.2f}%"
            f"{row['accuracy_change_pp']:>16.4f}"
        )

    baseline_worst = min(
        summary_rows,
        key=lambda row: row["baseline_mean"]
    )

    combined_worst = min(
        summary_rows,
        key=lambda row: row["combined_mean"]
    )

    largest_drop = min(
        summary_rows,
        key=lambda row: row["accuracy_change_pp"]
    )

    worst_seed_drop = min(
        rows,
        key=lambda row: float(
            row["accuracy_change_pp"]
        )
    )

    print("\nWorst baseline class:")

    print(
        f"Digit {baseline_worst['digit']}: "
        f"{baseline_worst['baseline_mean'] * 100:.4f}%"
    )

    print("\nWorst combined class:")

    print(
        f"Digit {combined_worst['digit']}: "
        f"{combined_worst['combined_mean'] * 100:.4f}%"
    )

    print("\nLargest mean accuracy reduction:")

    print(
        f"Digit {largest_drop['digit']}: "
        f"{largest_drop['accuracy_change_pp']:.4f} pp"
    )

    print("\nLargest individual-seed reduction:")

    print(
        f"Seed {worst_seed_drop['seed']}, "
        f"Digit {worst_seed_drop['digit']}: "
        f"{float(worst_seed_drop['accuracy_change_pp']):.4f} pp"
    )

    print("\nSlice summary saved successfully.")

    return summary_rows

if __name__ == "__main__":

    if "--verify" in sys.argv:

        verify_slices()

    elif "--summary" in sys.argv:

        summary_rows = summarize_slices()

        plot_slices(summary_rows)

    else:

        main()

        summary_rows = summarize_slices()

        plot_slices(summary_rows)