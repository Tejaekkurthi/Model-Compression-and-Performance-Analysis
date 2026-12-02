# Compress and Measure

AIGC 5500 - Advanced Deep Learning

Lab 10 - Model Compression

## Introduction

In this study, we conduct an experiment with post-training quantization and structured pruning for a multilayer perceptron that is trained using Digits dataset. In our experiments, we measure test accuracy, size of the network in disk, additional memory usage, and inference time using my own CPU.

The ultimate goal is to find out whether reducing the size of the model makes it faster, whether there is an accuracy loss when compressing and whether the overall accuracy masks individual digit class accuracy losses.

This piece is made up of five experiments:

1. Training and measuring a baseline model.
2. Dynamic INT8 post-training quantization.
3. Structured pruning at three different sizes.
4. Combining structured pruning and quantization.
5. Per-class accuracy evaluation and model card documentation.

## Dataset and Model

The experiments use the Digits dataset available in scikit-learn.

| Property | Value |
|---|---|
| Total images | 1797 |
| Training images | 1438 |
| Test images | 359 |
| Image dimensions | 8 x 8 |
| Input features | 64 |
| Output classes | 10 |
| Pixel normalization | Divide by 16 |
| Dataset split seed | 0 |
| Experimental seeds | 0, 1, 2 |

The same fixed training and test split was used throughout the experiments.

The baseline model is a fully connected neural network with the following architecture:

- Input layer: 64 features
- Hidden layer 1: 1024 neurons
- ReLU activation
- Hidden layer 2: 1024 neurons
- ReLU activation
- Output layer: 10 classes

The baseline contains 1,126,410 parameters.

### Training configuration

| Hyperparameter | Value |
|---|---|
| Optimizer | Adam |
| Loss function | Cross-entropy |
| Learning rate | 0.003 |
| Batch size | 64 |
| Baseline training epochs | 60 |
| Pruning fine-tuning epochs | 20 |
| Device | CPU |
| Seeds | 0, 1, 2 |

## Setup

The project was developed using Python 3.14.6 and CPU-only PyTorch.

Create a virtual environment:

```powershell
python -m venv .venv
```

Activate the environment on Windows:

```powershell
.\.venv\Scripts\Activate.ps1
```

Install the dependencies:

```powershell
python -m pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
```

The requirements.txt file was generated using pip freeze.


## Run

Run all commands from the root directory of the repository using the activated virtual environment.

### Starter verification

```powershell
python lab10_starter.py
```

The original starter file was executed without modifications to verify the environment and measurement functions.

### Piece 1 - Baseline

```powershell
python baseline.py
```

Run the second timing session at a different time:

```powershell
python baseline.py --repeat-timing
```

### Piece 2 - Post-training quantization

```powershell
python quantize.py
```

Run the second timing session at a different time:

```powershell
python quantize.py --repeat-timing
```

### Piece 3 - Structured pruning

Verify the pruning implementation:

```powershell
python prune.py --verify
```

Run the pruning and fine-tuning experiments:

```powershell
python prune.py
```

Run the second timing session at a different time:

```powershell
python prune.py --repeat-timing
```

### Piece 4 - Combined compression

Verify the combined model:

```powershell
python table.py --verify
```

Run the combined compression experiment:

```powershell
python table.py
```

Run the second timing session at a different time:

```powershell
python table.py --repeat-timing
```

Generate the final comparison table, decision-rule results and accuracy-latency figures:

```powershell
python table.py --build-table
```

### Piece 5 - Slice evaluation

Verify the per-class accuracy calculation:

```powershell
python slices.py --verify
```

Run the complete slice evaluation:

```powershell
python slices.py
```

The slice summary and figure can also be regenerated from the existing slice results:

```powershell
python slices.py --summary
```

Each repeat-timing order should be carried out once for each experiment run separately. Repeat-timing orders add the second timing trial to the previously obtained data.

Trained Checkpoints
Trained checkpoints are created locally within the models folder. They are not included in Git as they can be regenerated using the scripts provided.

## Hardware and versions

- CPU: Intel Core i5-8350U @ 1.70 GHz
- Physical cores: 4
- Logical processors: 8
- RAM: 31.84 GB
- Operating system: Windows 11
- Python: 3.14.6
- PyTorch: 2.15.0+cpu
- NumPy: 2.5.5
- Scikit-learn: 1.9.1
- Matplotlib: 3.11.2
- psutil: 7.2.2
- Quantization backend: oneDNN
- Inference measurement threads: 1

### Execution time

The recorded execution times for the main experiments were:

| Experiment | Runtime (seconds) |
|---|---:|
| Baseline | 85.79 |
| Quantization | 18.38 |
| Structured pruning and control | 98.28 |
| Combined compression | 19.05 |
| Total for these four main runs | 221.50 |

These four main experiments took approximately 3 minutes and 42 seconds.

This does not include environment installation, separate timing sessions, verification commands, final table generation or slice evaluation.

### Fresh-clone reproduction test

The reproduction test was completed on December 1, 2026, using a separate clone named `Lab10-Reproduction-Test` and a fresh virtual environment with dependencies installed from `requirements.txt`.

All five experimental pieces were reproduced successfully without modifying the Python source code.

| Verification | Result |
|---|---|
| Model configurations | 7/7 reproduced |
| Model accuracy values | 21/21 exact matches |
| Serialized model sizes | 7/7 exact matches |
| Timing measurements | 28/28 generated |
| Pairwise comparisons | 21/21 generated |
| Per-class slice comparisons | 30/30 exact matches |
| Per-class summary rows | 10/10 exact matches |
| Figures | 3/3 regenerated |

### Reproduction runtime

| Experiment | Original (seconds) | Reproduced (seconds) |
|---|---:|---:|
| Baseline | 85.79 | 86.10 |
| INT8 quantization | 18.38 | 18.29 |
| Structured pruning | 98.28 | 97.83 |
| Combined compression | 19.05 | 18.02 |
| Total main experimental runtime | 221.50 | 220.24 |

The total elapsed reproduction time was 2344.34 seconds (39 minutes and 4.34 seconds), including verification, repeated timing measurements, figure generation and waiting periods between commands.

The four main experimental runs took 220.24 seconds. Dependency installation was completed before the stopwatch was started. The active runtime of additional commands was not measured separately.

### Reproduction observations

Git comparison confirmed exact matches for all seed-level accuracies, mean accuracies and serialized model sizes. Both slice CSV files were identical to the original results.

Memory differences remained within the predefined 1 MB measurement noise threshold.

Latency measurements varied between runs. The reproduced baseline had lower timing variability, and applying the unchanged decision rule identified all three structured pruning configurations as faster than the baseline across all four latency metrics.

The original prediction, decision rule and experimental results remain unchanged. The reproduced results were used only to verify reproducibility.

## Measurement conditions

- Power supply: Laptop connected to charger
- Background applications:
  - WhatsApp
  - Notepad
  - Windows File Explorer
  - Microsoft Edge
  - PyCharm
- Inference threads: 1
- Warm-up passes: 30
- Timing repetitions: 300
- Latency batch sizes: 1 and 32
- Memory measurement batch size: 256
- Cost measurement seed: 0
- Timing sessions: 2

The experiments were conducted under typical laptop usage conditions. No attempt was made to monitor background CPU usage.

There was substantial latency variability during the baseline between the two timing runs. Both of the measurements were kept due to this variability. The cause of the latency variability was never determined.

### Measurement protocol

No changes were made to the measurement functions defined in lab10_starter.py.

Accuracy on the fixed test set was measured for all three random seeds.

Size of the model was measured by saving the entire model to disk using torch.save, with results measured in KBs using 1024 bytes per KB.

Extra memory was measured by the increment of the resident memory used by the process after loading the model and doing a forward pass with batch size of 256. The value reported was the median over five new Python processes.

Latency measurements were done with 30 warm up passes and then 300 timed passes. Measurements of median (p50) and 95th percentile (p95) latencies were recorded.

This process was repeated twice per each configuration.

## Prediction (written before piece 3 was measured)

I believe that structured pruning will result in a smaller model since the removal of whole hidden neurons leads to a reduction in the dimensionality of the weight matrices.

I predict that the models with one-fourth and one-eighth of the hidden neurons to perform reasonably well after fine-tuning since the original model is large for the Digits dataset. But I think that the model with one-sixteenth of the hidden neurons is more likely to lose accuracy.

I believe that the inference latency will be reduced as the hidden layers get smaller due to lesser matrix multiplications. However, I don't think that the latency reduction will be proportional to the reduction in parameter count.

## Decision rule (written before the table)

- Accuracy: I will consider an accuracy difference meaningful only when the accuracy ranges across the three seeds do not overlap.
- Latency: I will compare the average of the two repeated timing measurements. I will consider a latency difference meaningful only when it exceeds the larger run-to-run timing difference of the two configurations being compared.
- The latency rule will be applied separately to the median and 95th percentile measurements for batch sizes 1 and 32.
- Model size: I will compare the measured serialized model sizes in KB.
- Memory: Differences smaller than 1 MB will be treated as measurement noise rather than meaningful improvements.

In the event that a particular difference does not meet the decision rule, I shall not call it an improvement but will say that it is inconclusive.

## Results

### Piece 1 - Measured baseline

The baseline model was trained for 60 epochs using seeds 0, 1 and 2.

| Seed | Test accuracy (%) | Parameters | Training time (s) |
|---|---:|---:|---:|
| 0 | 98.6072 | 1126410 | 23.36 |
| 1 | 98.6072 | 1126410 | 21.89 |
| 2 | 98.3287 | 1126410 | 22.16 |
| Mean | 98.5144 | 1126410 | 22.47 |

The difference between the highest and lowest seed accuracy was approximately 0.2786 percentage points.

The baseline model achieved high accuracy on the Digits dataset. Since the dataset is small compared with the number of model parameters, I expected that there would be room for compression.

Baseline size was 4404.38 KB, and the additional memory consumed was 9.00 MB.

There was significant variation between the two timings. For instance, the median latency of batch 1 increased from 0.1763 ms to 0.6208 ms. The variations are significant in analyzing the compression outcome.

Result files:

- [Baseline accuracy](results/baseline_accuracy.csv)
- [Baseline cost](results/baseline_cost.csv)
- [Baseline latency](results/baseline_latency.csv)

### Piece 2 - Post-training quantization

DYNAMIC INT8 QUANTIZATION
Dynamic INT8 quantization was used for the trained baseline models through torch.ao.quantization.quantize_dynamic on the Linear layers and torch.qint8.

No extra training was done for quantization.

All three Linear layer weights have been converted into quantized INT8 weights. It was confirmed for every seed value.

In dynamic quantization, the weights are stored in quantized format. Input activations get quantized dynamically at inference time. Quantized Linear operations use integer arithmetic with integer accumulation. The output is returned in floating point format.

The input and output values, biases, and non-quantized operations such as ReLU are kept in floating point.

| Seed | Baseline accuracy (%) | Quantized accuracy (%) | Change (pp) |
|---|---:|---:|---:|
| 0 | 98.6072 | 98.6072 | 0.0000 |
| 1 | 98.6072 | 98.6072 | 0.0000 |
| 2 | 98.3287 | 98.3287 | 0.0000 |
| Mean | 98.5144 | 98.5144 | 0.0000 |

Accuracy remained exactly the same in all three seeds after quantization.

The results for class accuracy per class did not show any change in accuracy for all 30 classes in each of the seeds. Hence, no accuracy changes in any class was found to be higher than the variance in seed accuracies.

Layer weights were confirmed, but layer-wise accuracy sensitivity analysis was not performed.

| Metric | Baseline | Quantized |
|---|---:|---:|
| Size (KB) | 4404.38 | 1111.82 |
| Extra memory (MB) | 9.00 | 11.68 |
| Mean batch 1 p50 (ms) | 0.3986 | 0.4885 |
| Mean batch 1 p95 (ms) | 0.5598 | 0.6161 |
| Mean batch 32 p50 (ms) | 2.4552 | 1.0501 |
| Mean batch 32 p95 (ms) | 3.0470 | 1.1618 |

Quantization decreased the size of the model by about 74.76% making it 3.96 times smaller.

However, additional memory increased by about 2.68 MB. It went beyond the 1 MB memory limit according to my decision criterion.

Though batch 32 latency became smaller after quantization, the difference did not surpass the timing variability of the baseline. Thus, all four comparisons between the baseline latency and quantized models' latencies were inconclusive.

Additional memory might be connected with the quantization backend, and I have not profiled the quantization backend to identify the reason for sure.

Thus, this experiment demonstrated that a small model size does not always mean small memory usage and fast inference.

Result files:

- [Quantized accuracy](results/quantized_accuracy.csv)
- [Quantized cost](results/quantized_cost.csv)
- [Quantized latency](results/quantized_latency.csv)
- [Quantized layer verification](results/quantized_layers.csv)
- [Quantized class accuracy](results/quantized_class_accuracy.csv)

### Piece 3 - Structured pruning

My choice was to go with structured pruning rather than knowledge distillation.

The pruning process is done by ranking the neurons in every hidden layer by their L2 norm of the incoming weights. Neurons with the highest norms are kept.

Copies of the rows of selected weights, biases, and columns of related weights are placed in a small dense network.

Both hidden layers are shrunk down to the same size. In contrast to unstructured pruning, the dimensions of the weight matrix are actually changed, not just some weights are set to zero.

Three pruning options are considered.

| Configuration | Architecture | Parameters | Parameter reduction (%) |
|---|---|---:|---:|
| Baseline | 64-1024-1024-10 | 1126410 | 0.00 |
| Pruned_256 | 64-256-256-10 | 85002 | 92.45 |
| Pruned_128 | 64-128-128-10 | 26122 | 97.68 |
| Pruned_64 | 64-64-64-10 | 8970 | 99.20 |

Each pruned network was fine-tuned for 20 epochs using Adam with a learning rate of 0.003 and a batch size of 64.

One more unpruned network was trained for an additional 20 epochs using the same fine-tuning parameters. It allows us to separate the impact of pruning and additional training.

The initial baseline was trained for 60 epochs, whereas the pruned networks and unpruned control were additionally trained for 20 epochs.

#### Accuracy before and after fine-tuning

All values are test accuracy percentages.

| Configuration | Seed | Before | After |
|---|---:|---:|---:|
| Pruned_256 | 0 | 92.48 | 98.05 |
| Pruned_256 | 1 | 92.76 | 98.33 |
| Pruned_256 | 2 | 90.81 | 98.05 |
| Pruned_128 | 0 | 82.45 | 98.05 |
| Pruned_128 | 1 | 81.62 | 98.05 |
| Pruned_128 | 2 | 57.38 | 98.05 |
| Pruned_64 | 0 | 65.46 | 97.77 |
| Pruned_64 | 1 | 58.50 | 98.33 |
| Pruned_64 | 2 | 38.16 | 98.33 |
| Unpruned_Control | 0 | 98.61 | 98.33 |
| Unpruned_Control | 1 | 98.61 | 98.05 |
| Unpruned_Control | 2 | 98.33 | 98.05 |

From the analysis of the findings, it is clear that pruning made the network less accurate initially, particularly when 64 neurons were pruned in every hidden layer.

This was because fine-tuning improved the accuracy significantly.

#### Mean accuracy and storage

| Configuration | Mean before (%) | Mean after (%) | Size (KB) | Extra memory (MB) |
|---|---:|---:|---:|---:|
| Pruned_256 | 92.01 | 98.14 | 336.38 | 2.60 |
| Pruned_128 | 73.82 | 98.05 | 106.38 | 1.90 |
| Pruned_64 | 54.04 | 98.14 | 39.38 | 1.71 |
| Unpruned_Control | 98.51 | 98.14 | 4404.38 | 9.09 |

Pruned_64 has a reduction rate of about 99.11 percent with regard to serialized storage when compared to the baseline.

All three pruned models required less memory overhead compared to the baseline with an excess of 1 MB.

The differences between the memory requirements for the three pruned models were less than 1 MB and hence inconclusive.

#### Comparison with my original prediction

The prediction regarding model size reduction was confirmed based on the obtained results.

Further, I predicted that the smallest model would be at the highest risk of becoming less accurate. It could be seen before fine-tuning, when Pruned_64 model demonstrated much lower accuracy.

Yet, after fine-tuning, the Pruned_64 model reached the similar mean accuracy compared to the Pruned_256 model. It was somewhat better than my expectations.

The median latency reduced with the decrease in hidden layers. At the same time, the comparison with the initial baseline was inconclusive due to the high variability in latency times.

The Pruned_64 model turned out to be faster than the control one in all four measurements according to the decision rule.

The results indicate that the decrease in latency does not occur proportionally to parameter count reduction.

Result files:

- [Pruning accuracy](results/pruning_accuracy.csv)
- [Pruning cost](results/pruning_cost.csv)
- [Pruning latency](results/pruning_latency.csv)

### Piece 4 - Combined compression

In regard to the combined experiment, I chose the Pruned_64 model since it is the model with the smallest architecture out of the three pruned models.

INT8 quantization is done dynamically after pruning and fine-tuning.

The combined architecture is 64-64-64-10. The three Linear layers were confirmed to have quantized INT8 weights.

| Seed | Baseline (%) | Pruned_64 (%) | Combined INT8 (%) |
|---|---:|---:|---:|
| 0 | 98.6072 | 97.7716 | 97.4930 |
| 1 | 98.6072 | 98.3287 | 98.0501 |
| 2 | 98.3287 | 98.3287 | 98.3287 |
| Mean | 98.5144 | 98.1430 | 97.9573 |

This model obtained an average accuracy of 97.96%, which is about 0.56 percentage points lower than the original baseline.

It occupied 14.94 KB of serialized space, which is about 99.66% less than the baseline.

Nevertheless, this model was slower than the Pruned_64 model for all four latency metrics. This model required about 4.04 MB more additional memory than the Pruned_64 model.

This finding was significant because the smallest model in terms of disk usage was not necessarily the fastest model when inferencing.

#### Final comparison table

Accuracy figures are in percentages. Size, memory, and latency data have seed 0. Latency numbers are the averages from the two timing trials.

| Configuration | Seed 0 | Seed 1 | Seed 2 | Mean accuracy | Size (KB) | Memory (MB) | B1 p50 (ms) | B1 p95 (ms) | B32 p50 (ms) | B32 p95 (ms) |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Baseline | 98.6072 | 98.6072 | 98.3287 | 98.5144 | 4404.38 | 9.00 | 0.3986 | 0.5598 | 2.4552 | 3.0470 |
| Quantized | 98.6072 | 98.6072 | 98.3287 | 98.5144 | 1111.82 | 11.68 | 0.4885 | 0.6161 | 1.0501 | 1.1618 |
| Pruned_256 | 98.0501 | 98.3287 | 98.0501 | 98.1430 | 336.38 | 2.60 | 0.0779 | 0.0857 | 0.1541 | 0.1883 |
| Pruned_128 | 98.0501 | 98.0501 | 98.0501 | 98.0501 | 106.38 | 1.90 | 0.0716 | 0.0816 | 0.1021 | 0.1727 |
| Pruned_64 | 97.7716 | 98.3287 | 98.3287 | 98.1430 | 39.38 | 1.71 | 0.0690 | 0.0980 | 0.0842 | 0.1227 |
| Combined_64_INT8 | 97.4930 | 98.0501 | 98.3287 | 97.9573 | 14.94 | 5.75 | 0.3449 | 0.5127 | 0.4509 | 0.6216 |
| Unpruned_Control | 98.3287 | 98.0501 | 98.0501 | 98.1430 | 4404.38 | 9.09 | 0.1775 | 0.2677 | 1.1397 | 2.1768 |

The full machine-readable comparison table with accuracy ranges for both timing runs and run-to-run comparisons is included in [final_comparison.csv](results/final_comparison.csv).

#### Batch size 1 - Both timing sessions

All latency values are in milliseconds, measured using one CPU thread.

| Configuration | Session 1 p50 | Session 2 p50 | Session 1 p95 | Session 2 p95 |
|---|---:|---:|---:|---:|
| Baseline | 0.1763 | 0.6208 | 0.2652 | 0.8544 |
| Quantized | 0.4871 | 0.4898 | 0.5405 | 0.6918 |
| Pruned_256 | 0.0767 | 0.0791 | 0.0848 | 0.0866 |
| Pruned_128 | 0.0710 | 0.0723 | 0.0797 | 0.0834 |
| Pruned_64 | 0.0691 | 0.0690 | 0.0903 | 0.1057 |
| Combined_64_INT8 | 0.3464 | 0.3433 | 0.6385 | 0.3868 |
| Unpruned_Control | 0.1862 | 0.1689 | 0.2811 | 0.2542 |

#### Batch size 32 - Both timing sessions

All latency values are in milliseconds, measured using one CPU thread.

| Configuration | Session 1 p50 | Session 2 p50 | Session 1 p95 | Session 2 p95 |
|---|---:|---:|---:|---:|
| Baseline | 1.1496 | 3.7607 | 1.3246 | 4.7693 |
| Quantized | 1.0494 | 1.0507 | 1.1498 | 1.1738 |
| Pruned_256 | 0.1540 | 0.1541 | 0.2021 | 0.1746 |
| Pruned_128 | 0.1026 | 0.1015 | 0.2146 | 0.1307 |
| Pruned_64 | 0.0845 | 0.0839 | 0.1076 | 0.1377 |
| Combined_64_INT8 | 0.4494 | 0.4524 | 0.7329 | 0.5103 |
| Unpruned_Control | 1.1350 | 1.1445 | 1.2567 | 3.0968 |

#### Applying the decision rule

The decision rule was applied programmatically to all 21 possible pairs of comparisons involving the seven configurations.

For accuracy, I verified that there was no overlap between the minimum and maximum accuracies found with the three seeds.

For latency, I computed the absolute difference in the timing runs performed on each configuration. A difference between configurations was significant only if it was greater than the larger of the two run-to-run differences.

The following table presents all 21 pair comparisons. Each entry represents the second configuration compared against the first one.

Abbreviations:

- I: Inconclusive
- F: Faster
- S: Slower

| First configuration | Second configuration | Accuracy | Size | Memory | B1 p50 | B1 p95 | B32 p50 | B32 p95 |
|---|---|---|---|---|---|---|---|---|
| Baseline | Quantized | I | Smaller | Higher | I | I | I | I |
| Baseline | Pruned_256 | I | Smaller | Lower | I | I | I | I |
| Baseline | Pruned_128 | Lower | Smaller | Lower | I | I | I | I |
| Baseline | Pruned_64 | I | Smaller | Lower | I | I | I | I |
| Baseline | Combined_64_INT8 | I | Smaller | Lower | I | I | I | I |
| Baseline | Unpruned_Control | I | Same | I | I | I | I | I |
| Quantized | Pruned_256 | I | Smaller | Lower | F | F | F | F |
| Quantized | Pruned_128 | Lower | Smaller | Lower | F | F | F | F |
| Quantized | Pruned_64 | I | Smaller | Lower | F | F | F | F |
| Quantized | Combined_64_INT8 | I | Smaller | Lower | F | I | F | F |
| Quantized | Unpruned_Control | I | Larger | Lower | F | F | S | I |
| Pruned_256 | Pruned_128 | I | Smaller | I | F | F | F | I |
| Pruned_256 | Pruned_64 | I | Smaller | I | F | I | F | F |
| Pruned_256 | Combined_64_INT8 | I | Smaller | Higher | S | S | S | S |
| Pruned_256 | Unpruned_Control | I | Larger | Higher | S | S | S | S |
| Pruned_128 | Pruned_64 | I | Smaller | I | F | S | F | I |
| Pruned_128 | Combined_64_INT8 | I | Smaller | Higher | S | S | S | S |
| Pruned_128 | Unpruned_Control | I | Larger | Higher | S | S | S | S |
| Pruned_64 | Combined_64_INT8 | I | Smaller | Higher | S | S | S | S |
| Pruned_64 | Unpruned_Control | I | Larger | Higher | S | S | S | S |
| Combined_64_INT8 | Unpruned_Control | I | Larger | Higher | F | I | S | I |

The numerical values and cutoffs can be found in [decision_rule_results.csv](results/decision_rule_results.csv).

These classifications were determined based on my pre-determined decision rule. They are not statistical significance tests.

Some important observations are:

1. Quantization preserved measured accuracy but increased extra memory.
2. All latency comparisons against the original baseline were inconclusive because of baseline timing variability.
3. Pruned_128 had lower accuracy than the baseline and quantized models under the accuracy decision rule.
4. All three pruned models were faster than the unpruned control across all four latency metrics.
5. The combined model was smaller but slower than all three floating-point pruned models.
6. Pruned_64 had the lowest observed median latency for both batch sizes, but it did not have the lowest batch 1 p95 latency.

#### Example of an inconclusive latency result

The batch 32 median latency values for the baseline were 1.1496 ms and 3.7607 ms.

The average was 2.4552 ms, while the run-to-run difference was 2.6111 ms.

The joint model showed that the average batch 32 median latency was 0.4509 ms.

Despite the run-to-run difference of 2.0043 ms, it was less than the run-to-run difference of the baseline, 2.6111 ms.

Thus, I cannot claim any performance gain on top of the baseline according to my criteria.

#### Accuracy-latency trade-off

**Batch size 1**

![Accuracy versus median latency for batch size 1](results/accuracy_vs_latency_batch1.png)

**Batch size 32**

![Accuracy versus median latency for batch size 32](results/accuracy_vs_latency_batch32.png)

The charts depict the correlation between mean test accuracy using the three seeds and the mean median latency of the two timing sessions.

The baseline model and quantized model performed best in terms of mean accuracy.

The Pruned_64 model obtained the least median latency value for both batches.

The hybrid model produced the least serialized size but had the greatest latency compared to the other pruned models.

Result files:

- [Combined model accuracy](results/combined_accuracy.csv)
- [Combined model cost](results/combined_cost.csv)
- [Combined model latency](results/combined_latency.csv)
- [Combined layer verification](results/combined_layers.csv)
- [Final comparison](results/final_comparison.csv)
- [Decision-rule results](results/decision_rule_results.csv)

### Piece 5 - Slices and model card

The last experiment evaluates per-class accuracy of the original baseline and the compressed version Combined_64_INT8.

Evaluation of all six trained checkpoints was performed on the same test data.

Accuracy for each digit was computed as the ratio of correct predictions of this digit to the total number of test samples belonging to this digit.

Per-class evaluation was double-checked by calculating the overall accuracy based on the counts per class and comparing it to the value returned by the accuracy function in the starter code.

All six overall accuracies matched the results of previous experiments.

#### Mean per-class accuracy across three seeds

| Digit | Test samples | Baseline (%) | Combined INT8 (%) | Change (pp) |
|---:|---:|---:|---:|---:|
| 0 | 27 | 100.00 | 100.00 | 0.0000 |
| 1 | 35 | 97.14 | 97.14 | 0.0000 |
| 2 | 36 | 100.00 | 99.07 | -0.9259 |
| 3 | 29 | 100.00 | 100.00 | 0.0000 |
| 4 | 30 | 100.00 | 98.89 | -1.1111 |
| 5 | 40 | 97.50 | 97.50 | 0.0000 |
| 6 | 44 | 97.73 | 97.73 | 0.0000 |
| 7 | 39 | 100.00 | 97.44 | -2.5641 |
| 8 | 38 | 97.37 | 95.61 | -1.7544 |
| 9 | 41 | 96.75 | 97.56 | +0.8130 |
| Overall | 359 | 98.51 | 97.96 | -0.5571 |

#### Per-class comparison figure

![Per-class accuracy before and after compression](results/per_class_accuracy.png)

#### Worst-performing class

The worst performing class of baseline was the digit 9 with a mean accuracy of 96.7480%.

The class with the worst performance after compression became digit 8, having a mean accuracy of 95.6140%.

The largest drop in accuracy was seen in digit 7, going down from 100% to 97.4359%, with a decrease of 2.5641 percentage points.

The biggest decrease in accuracy by single-seed basis was seen in digit 7 with seed 0, with accuracy dropping from 100% to 94.8718%.

#### Does overall accuracy hide class-specific changes?

Yes. The mean overall accuracy was reduced only by 0.5571%, whereas the digit 7 accuracy was reduced by 2.5641%.

It is important to note another result related to the seed 2. The mean overall accuracy of the baseline and combined models turned out to be equal – 98.3287%.

Still, there was a decline of 2.6316% in accuracy of digit 8 and increase in accuracy of digit 9 by 2.4390%.

Thus, the unchanged overall accuracy does not imply the unchanged accuracy of all classes.

Class-dependent results were obtained based on a small test sample and cannot be viewed as proof of similar behavior of the system on a large sample population.

Result files:

- [Individual per-class results for all seeds](results/slice_accuracy.csv)
- [Per-class summary](results/slice_summary.csv)

## Model card

The model card describes the intended use, dataset, model performance, worst-performing slices, computational costs, limitations and deployment restrictions.

See [MODEL_CARD.md](MODEL_CARD.md).

## Conclusion

Through this lab, I was able to learn that model compression is a trade-off of accuracy, storage, runtime memory, and inference latency.

Dynamic INT8 quantization made the baseline model smaller by 74.76% while not affecting the accuracy of any seed or digit classes. But the additional memory increased from 9.00 MB to 11.68 MB, and the difference in latency compared to the baseline model was inconclusive.

Structuring pruning made dense models considerably smaller. Despite the loss in accuracy after neurons were removed, fine-tuning brought back the lost accuracy.

The Pruned_64 model gave an approximate 98.14% accuracy rate with a size of 39.38 KB and an additional memory of 1.71 MB.

It also exhibited the lowest median latency for both batch sizes. The latency gains of the pruned model relative to the unpruned control satisfied the decision rule criteria in all four latency measures. Yet, the p95 latency of its batch 1 was not the lowest in the pruned models.

The model obtained through structured pruning together with INT8 quantization turned out to be the smallest in terms of size with 14.94 KB, and achieved an average accuracy of 97.96%.

While the size reduction due to the combination of both techniques was around 99.66% in comparison with the baseline model, it was inferior to the Pruned_64 floating-point model in speed and additional memory usage.

In case storage is the dominant criterion, I would choose the combined model; otherwise – the Pruned_64 model of floating-point type on this CPU.

However, the original baseline had significant latency variation. Thus, I cannot claim any latency improvement over it based on my decision rule, despite the observed latency being significantly lower on average.

Additionally, the slice analysis demonstrated how overall accuracy can mask significant improvements in individual classes. Class with the biggest accuracy drop was digit 7, while class 8 became the most poorly performing one after compression.

In summary, the findings provide strong support to the hypothesis stated in Module 10 about small models not necessarily being faster or better for deployment. Additionally, the findings demonstrate the importance of measuring hardware performance and analyzing slices of data rather than overall accuracy or number of parameters.

## Known limitations

- The Digits dataset is small, with only 359 test images.
- Each digit class contains only 27 to 44 test samples.
- Only three experimental seeds were used, and all seeds shared the same test split.
- The baseline network is large relative to the dataset, which may make it easier to compress.
- All experiments were performed on one CPU using one inference thread for cost measurements.
- Only two timing sessions were recorded for each configuration.
- The baseline showed substantial timing variability, and its exact cause was not established.
- Background CPU activity was not systematically monitored.
- Extra memory measurements include runtime and backend overhead, not only model weights.
- The exact source of increased memory usage after quantization was not profiled.
- The pruning widths and fine-tuning settings were not extensively tuned.
- Layer-wise accuracy sensitivity to quantization was not separately evaluated.
- The accuracy decision rule is a practical comparison rule, not a formal statistical significance test.
- Performance on other datasets, hardware, noisy images and real-world handwriting was not evaluated.
- PyTorch produced deprecation warnings related to dynamic quantization and quantized tensor storage. The experiments completed successfully using the recorded library versions, but future versions may require changes.
- The original measurements were obtained under normal laptop usage conditions rather than a fully isolated benchmarking environment.

The results are specific to this dataset, model, software environment and hardware. They should not be treated as general guarantees about model compression.