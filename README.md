# Wearable inference on simulated resistive memory

How much accuracy does a wearable motion classifier lose when stored weights vary after programming? This experiment compares three ways to train the same six-class classifier, then programs each one with IBM AIHWKit's statistical model of the RRAM conductance measurements reported by Wan and colleagues. The simulator evaluates inference at the three times for which IBM supplies fitted coefficients. [Wan et al., Nature (2022)](https://doi.org/10.1038/s41586-022-04992-8) · [IBM's implementation](https://github.com/IBM/aihwkit/blob/v1.2.0/src/aihwkit/inference/noise/reram.py)

## Results

At 24 hours, adding weight noise during fine-tuning raised mean held-out accuracy by **0.95 percentage points** relative to training with converters alone. The gains for the three training seeds were 1.94, 0.47 and 0.44 points. Full-precision accuracy fell by 0.26 points in the same comparison.

| Training branch | Digital | Converters only | 1 second | 24 hours | 48 hours |
| --- | ---: | ---: | ---: | ---: | ---: |
| Ideal arithmetic | 94.27% | 94.25% | 93.49% | 91.93% | 92.74% |
| Converter-aware | 94.24% | 94.22% | 93.55% | 92.00% | 92.80% |
| Converter + weight noise | 93.98% | 94.02% | 93.75% | 92.95% | 93.40% |

At 24 hours, the mean within-seed standard deviation across array draws was 2.25 points for ideal training, 2.02 for converter-aware training and 1.15 for training with weight noise. The 48-hour mean exceeded the 24-hour mean in all three branches. Each column uses a separate fitted device-error distribution and independent draws, so these values cannot establish a recovery trajectory for an individual array.

![Mean accuracy and standard deviation across three training seeds, with 12 array draws per seed at each retention time](results/accuracy.png)

## Experiment

The public UCI HAR smartphone dataset contains 2.56-second windows from a waist-worn accelerometer and gyroscope. A 561 → 96 → 6 MLP with a ReLU hidden layer classifies walking, stair ascent, stair descent, sitting, standing and lying down. It consumes the dataset's supplied time- and frequency-domain features. The published split assigns all 7,352 training windows to 21 people and all 2,947 test windows to nine other people. The loader verifies the archive SHA-256 and checks that the participant sets are disjoint. [Reyes-Ortiz et al., dataset and CC BY 4.0 license](https://doi.org/10.24432/C54S4K)

Each of three independent initializations receives 18 epochs of digital Adam pretraining. Each pretrained model is copied into three AIHWKit branches for 10 more epochs of Adam, with identical minibatches in identical order. All branches use the same tile mapping and optimizer settings. The training conditions differ only in their forward passes.

| Training branch | Forward pass during fine-tuning |
| --- | --- |
| Ideal arithmetic | Full precision |
| Converter-aware | Quantized inputs and outputs |
| Converter + weight noise | The same converters, plus fresh Gaussian weight noise for each tile and minibatch, with standard deviation 10% of the tile's largest absolute weight |

Noise injection follows the principle in NeuRRAM Fig. 4c. Here the training noise has a fixed relative standard deviation. The deployment model samples conductance-dependent errors from IBM's fits. Testing both converter-aware arms measures the incremental effect of training with weight noise. [Rasch et al., Nature Communications (2023)](https://doi.org/10.1038/s41467-023-40770-4)

### Mapping and evaluation

- The native IBM AIHWKit backend is `TorchInferenceRPUConfig` on CPU. AIHWKit handles tile mapping, analog matrix multiplication, training-time noise, conductance conversion, programming and retention sampling. A differential conductance pair encodes each signed weight at a maximum target conductance of 40 µS.
- The array limit is 256 × 256 logical weights. The first layer splits into three input tiles, and the output layer uses one tile. Bias, ReLU and partial-sum accumulation run digitally.
- The mapping uses AIHWKit's per-tile absolute-maximum weight scale, 6-bit input and 8-bit output converter settings, absolute-maximum input scaling and iterative bound management. Converter resolutions use symmetric steps of 1/62 and 1/254 of full scale. These choices describe the simulated system. The study does not model the complete NeuRRAM circuit.
- Every trained model is evaluated in full precision, through the converters with target weights, and after simulated programming at 1 second, 24 hours and 48 hours. Each retention condition has 12 independent array draws per training seed. All arms share the random draws within each seed and retention time. Each draw uses the same held-out windows. Accuracy summarizes windows and macro F1 weights each of the six classes equally.
- The device model fits a separate distribution at each measured time. Different times sample different arrays. The experiment measures variability across simulated arrays and training initializations on one participant split. Independent short-term read noise, line resistance, ADC offsets, feature-extraction costs, latency and energy are outside its scope. [Native hardware-aware training workflow](https://aihwkit.readthedocs.io/en/v1.2.0/hwa_training.html)

## Reproduce

From this directory, use Python 3.13 and a platform supported by the pinned AIHWKit release. The benchmark downloads and verifies the public UCI archive on first use. To preserve the published results, specify a separate output directory.

```sh
python3.13 -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements.txt
./run.sh --out .cache/reproduction
```

On macOS the launcher resolves OpenMP against the active PyTorch installation so AIHWKit and PyTorch share one runtime.

Two complete reruns, including one from a newly installed project environment, reproduced all 342 rows of the evaluation CSV byte for byte (SHA-256 `2407f715bcbc9e34f28083b8f484efb176ea36a54065b04743831d961b3cbad6`).

The CSV gives correct counts, denominators and six-by-six confusion matrices for each draw. Rows are true labels and columns are predictions, in the class order listed above. The manifest records software versions, file digests, tile dimensions, participant IDs and separate estimates of variability across seeds and arrays. [Raw evaluations](results/evaluations.csv) · [Run manifest](results/experiment.json)

The three NPZ files contain the digital weights for each training branch at the first prespecified seed, 11. Array keys match the PyTorch state-dict names in the network definition. With Matplotlib installed, `python plot.py` regenerates the figure from the manifest. [Network and experiment code](benchmark.py)
