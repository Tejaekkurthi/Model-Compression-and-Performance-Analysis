# Model Card – Combined Structured Pruning and INT8 Quantization

## Model Details and Intended Use

The model is a multilayer perceptron designed to classify handwritten digits from 0 to 9. The original architecture is 64–1024–1024–10. Structured pruning reduces the two hidden layers to 64 neurons each, followed by 20 epochs of fine-tuning and dynamic INT8 quantization.

The compressed model is intended for educational experiments and lightweight digit classification where storage is limited.

## Dataset

The experiment uses the scikit-learn Digits dataset, containing 1,797 grayscale images of size 8 × 8. Each image contains 64 normalized input features.

- Training samples: 1,438
- Test samples: 359
- Classes: 10
- Experimental seeds: 0, 1 and 2

The same fixed training and test split was used for every configuration.

## Model Performance

| Seed | Baseline | Combined INT8 |
|---|---:|---:|
| 0 | 98.61% | 97.49% |
| 1 | 98.61% | 98.05% |
| 2 | 98.33% | 98.33% |
| Mean | 98.51% | 97.96% |

The combined model reduced mean test accuracy by 0.56 percentage points. The accuracy ranges overlap, so the difference is inconclusive under the predetermined decision rule.

## Worst-Performing Slices

The worst baseline class was digit 9, with a mean accuracy of 96.75%. After compression, the worst class changed to digit 8, with a mean accuracy of 95.61%.

Digit 7 experienced the largest mean accuracy reduction, decreasing from 100% to 97.44%. For seed 0, digit 7 decreased from 100% to 94.87%.

These results show that the small overall accuracy reduction hides larger class-specific reductions. In seed 2, overall accuracy remained unchanged even though digit 8 became worse and digit 9 improved.

## Computational Costs

Measurements were performed on an Intel Core i5-8350U CPU using one inference thread. Cost measurements used seed 0.

| Metric | Baseline | Combined INT8 |
|---|---:|---:|
| Model size (KB) | 4404.38 | 14.94 |
| Extra memory (MB) | 9.00 | 5.75 |
| Batch 1 p50 (ms) | 0.3986 | 0.3449 |
| Batch 1 p95 (ms) | 0.5598 | 0.5127 |
| Batch 32 p50 (ms) | 2.4552 | 0.4509 |
| Batch 32 p95 (ms) | 3.0470 | 0.6216 |

Latency values are averages of two timing sessions. Extra memory was measured using batch size 256.

The combined model reduced serialized storage by 99.66%. However, its latency improvements over the baseline were inconclusive under the decision rule because of baseline timing variability. It was also slower than the floating-point Pruned 64 model across all four latency metrics.

## Limitations and Unknowns

The experiment uses a small dataset, three seeds, one fixed test split, one CPU and one inference thread. Each digit class contains only 27–44 test images.

Performance on other datasets, hardware, noisy images and real-world handwriting was not evaluated. Compression settings were not extensively tuned. The exact cause of timing variability and quantization-related memory overhead was not established.

## Deployment Restrictions

I would not deploy this compressed model for automatic recognition of financial account numbers without additional validation and human verification. Incorrect digit predictions could cause serious errors, and the overall accuracy does not fully represent the performance of individual digit classes.

The model should be treated as an educational compression experiment rather than a production-ready recognition system.