import csv
import time
import sys
from pathlib import Path
from datetime import datetime

import torch
import torch.nn as nn
import lab10_starter as S


# Experiment settings
SEEDS = [0, 1, 2]
EPOCHS = 60
BATCH_SIZE = 64
LEARNING_RATE = 0.003

RESULTS = Path("results")
MODELS = Path("models")

RESULTS.mkdir(exist_ok=True)
MODELS.mkdir(exist_ok=True)

torch.set_num_threads(1)


# Baseline architecture
def build_model():
    return nn.Sequential(
        nn.Linear(64, 1024),
        nn.ReLU(),
        nn.Linear(1024, 1024),
        nn.ReLU(),
        nn.Linear(1024, 10)
    )


# Training function
def train_model(model, Xtr, ytr, epochs=60, lr=0.003):

    optimizer = torch.optim.Adam(
        model.parameters(), lr=lr
    )

    criterion = nn.CrossEntropyLoss()

    for epoch in range(epochs):

        model.train()
        indices = torch.randperm(len(Xtr))
        total_loss = 0.0

        for start in range(0, len(Xtr), BATCH_SIZE):

            batch_indices = indices[start:start + BATCH_SIZE]

            X_batch = Xtr[batch_indices]
            y_batch = ytr[batch_indices]

            optimizer.zero_grad()

            outputs = model(X_batch)
            loss = criterion(outputs, y_batch)

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * len(X_batch)

        if (epoch + 1) % 10 == 0:

            average_loss = total_loss / len(Xtr)

            print(
                f"Epoch {epoch + 1}/{epochs}, "
                f"Loss: {average_loss:.4f}"
            )

    return model.eval()


# Timing measurements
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
            "configuration": "Baseline",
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


# Save CSV results
def save_csv(path, rows, append=False):

    write_header = not append or not path.exists()
    mode = "a" if append else "w"

    with open(path, mode, newline="") as file:

        writer = csv.DictWriter(
            file, fieldnames=list(rows[0].keys())
        )

        if write_header:
            writer.writeheader()

        writer.writerows(rows)


def main():

    start_time = time.perf_counter()

    # Fixed dataset split for every seed
    Xtr, ytr, Xte, yte = S.load_digits_split(0)

    print("Training shape:", Xtr.shape)
    print("Testing shape:", Xte.shape)

    accuracy_rows = []

    # Train baseline for all three seeds
    for seed in SEEDS:

        print(f"\nTraining baseline: Seed {seed}")

        S.set_seed(seed)

        model = build_model()

        training_start = time.perf_counter()

        model = train_model(
            model,
            Xtr,
            ytr,
            epochs=EPOCHS,
            lr=LEARNING_RATE
        )

        training_time = time.perf_counter() - training_start

        test_accuracy = S.accuracy(model, Xte, yte)

        parameters = sum(
            p.numel() for p in model.parameters()
        )

        print(f"Test accuracy: {test_accuracy:.4f}")
        print(f"Parameters: {parameters:,}")
        print(f"Training time: {training_time:.2f} seconds")

        accuracy_rows.append({
            "configuration": "Baseline",
            "seed": seed,
            "accuracy": test_accuracy,
            "parameters": parameters,
            "training_time_seconds": training_time
        })

        torch.save(
            model,
            MODELS / f"baseline_seed{seed}.pt"
        )

    save_csv(
        RESULTS / "baseline_accuracy.csv",
        accuracy_rows
    )

    # Measure cost using seed 0
    model = torch.load(
        MODELS / "baseline_seed0.pt",
        weights_only=False
    )

    model.eval()

    size = S.size_kb(model)
    memory = S.peak_memory_mb(model, batch=256)

    print("\nBaseline cost measurements")
    print(f"Size on disk: {size:.2f} KB")
    print(f"Extra memory: {memory:.2f} MB")

    cost_rows = [{
        "configuration": "Baseline",
        "seed": 0,
        "size_kb": size,
        "extra_memory_mb": memory,
        "memory_batch_size": 256
    }]

    save_csv(
        RESULTS / "baseline_cost.csv",
        cost_rows
    )

    # First timing session
    timing_rows = measure_latency(model, Xte, session=1)

    save_csv(
        RESULTS / "baseline_latency.csv",
        timing_rows
    )

    total_time = time.perf_counter() - start_time

    print(f"\nTotal runtime: {total_time:.2f} seconds")
    print("Baseline results saved successfully.")


# Repeat timing without retraining
def repeat_timing():

    _, _, Xte, _ = S.load_digits_split(0)

    model = torch.load(
        MODELS / "baseline_seed0.pt",
        weights_only=False
    )

    model.eval()

    timing_rows = measure_latency(
        model, Xte, session=2
    )

    save_csv(
        RESULTS / "baseline_latency.csv",
        timing_rows,
        append=True
    )

    print("Second timing session saved successfully.")


if __name__ == "__main__":

    if "--repeat-timing" in sys.argv:
        repeat_timing()
    else:
        main()