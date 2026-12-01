# Compress and Measure

AIGC 5500 – Advanced Deep Learning

Lab 10 – Model Compression

This project investigates post-training quantization and structured pruning of a multilayer perceptron trained on the Digits dataset. The experiments compare test accuracy, model size on disk, extra memory usage and inference latency on my own CPU.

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

The experiments were performed under normal laptop usage
conditions. Background CPU activity was not systematically
monitored.

The baseline showed considerable latency variation between
the two timing sessions. Both measurements were retained
to account for this variability. The exact cause of the
variation was not established.

## Prediction (written before piece 3 was measured)

I expect structured pruning to reduce the model size because removing entire hidden neurons reduces the dimensions of the weight matrices.

I expect the models retaining one-quarter and one-eighth of the hidden neurons to maintain relatively good accuracy after fine-tuning because the original network is large for the Digits dataset. However, I expect the model retaining one-sixteenth of the hidden neurons to have a greater risk of losing accuracy.

I expect inference latency to decrease as the hidden layers become smaller because fewer matrix operations are required. However, I do not expect the latency reduction to be directly proportional to the reduction in parameter count because of computational overhead and CPU behaviour.

## Decision rule (written before the table)

- Accuracy: I will consider an accuracy difference meaningful only when the accuracy ranges across the three seeds do not overlap.
- Latency: I will compare the average of the two repeated timing measurements. I will consider a latency difference meaningful only when it exceeds the larger run-to-run timing difference of the two configurations being compared.
- The latency rule will be applied separately to the median and 95th percentile measurements for batch sizes 1 and 32.
- Model size: I will compare the measured serialized model sizes in KB.
- Memory: Differences smaller than 1 MB will be treated as measurement noise rather than meaningful improvements.

If a difference does not satisfy the decision rule, I will report it as inconclusive rather than claim an improvement.