# ECG Signal Quality Assessment Under Multiple Image Representations

A comparative study of recurrence plots (RP), continuous wavelet scalograms (CWT) and Gramian angular fields (GAF) as CNN inputs for telling clean ECG windows from motion-noisy ones.

CS9548 group project, Western University (instructor: Dr. Boyu Wang). Group: Therese Uwiragiye, Humzah Zahid Malik, Jae Joon Han, Tridib Raj Nag.

## What this project does

Wearable ECG devices raise many false alarms because electrode-motion noise can look like an arrhythmia. Before an alarm is trusted, the signal should be checked for quality.

We cut ECG into 5 second windows, add electrode-motion noise at four levels, turn every window into a 224 x 224 grey image (RP, CWT or GAF), and fine-tune ImageNet-pretrained CNNs to classify the window as clean (0) or noisy (1). The question: how well does each image type help the CNN, and how does that change with the noise level? To our knowledge no earlier study has used aforementioned image representations under a comparative analysis setup for ECG quality assessment.

## Main results

Test set (new patients, 37,870 windows, about 80% noisy). Mean of the five fold models. Noisy is the positive class.

| Model + image | Balanced accuracy | AUROC | Clean recall | Arrhythmia error (lower is better) |
|---|---|---|---|---|
| AlexNet + CWT | 0.875 | 0.954 | 0.805 | 0.121 |
| AlexNet + RP | 0.874 | 0.953 | 0.804 | 0.135 |
| AlexNet + GAF | 0.769 | 0.871 | 0.629 | 0.288 |
| SqueezeNet + CWT | 0.870 | 0.967 | 0.761 | 0.165 |
| SqueezeNet + RP | 0.884 | 0.965 | 0.810 | 0.258 |
| SqueezeNet + GAF | 0.788 | 0.892 | 0.637 | 0.326 |

- How the signal becomes an image mattered more than which network was used.
- A bigger network did not guarantee a better result: SqueezeNet has about 79 times fewer parameters than AlexNet (0.72 million vs 57.0 million) and lands within 0.02 balanced accuracy for the same image type.
- CWT and RP reach about 0.87 to 0.88 balanced accuracy. GAF (limited to 32 x 32) is 0.08 to 0.11 lower.
- SqueezeNet + RP rejected 95.8% of the noise. AlexNet + CWT kept 87.9% of the clean arrhythmia windows.

## Method in short

**Data.** MIT-BIH Arrhythmia Database (lead MLII, 360 Hz, 43 records: 22 for training, 21 for testing, split by patient record) and the electrode-motion recording (`em`) of the MIT-BIH Noise Stress Test Database (NSTDB).

**Windows.**
1. Band-pass filter the clean ECG, 0.5 to 50 Hz (4th order Butterworth, zero phase).
2. Cut non-overlapping 5 second windows (1,800 samples). Windows with paced or unclassifiable beats are left out.
3. Add the filtered noise at 12, 6, 0 and -6 dB, so each clean window gives 1 clean and 4 noisy windows.
4. Z-score every window.

Each cross-validation fold and the test set draw noise from disjoint time intervals of the noise recording. Labels come from the added noise, not from expert annotation. Every window also carries a rhythm label (arrhythmia or not) used for the arrhythmia error.

**Image types** (all end up as 224 x 224, uint8):
- **RP:** distance between delay vectors (embedding dimension 2, delay 1), so heartbeats draw a regular grid and noise breaks it.
- **CWT:** Morlet wavelet scalogram, absolute value resized with antialiasing, each image scaled to 0..255.
- **GAF:** summation field computed on 32 blocks of the window (32 x 32), then enlarged to 224 x 224.

**Models.** AlexNet and SqueezeNet 1.1, ImageNet-pretrained, new 2-class head, all layers fine-tuned (the code also supports ResNet-50, which is not part of the final results).

**Training.** Adam, learning rate 1e-4 multiplied by 0.1 every 5 epochs, batch size 20, 8 epochs, class-weighted cross-entropy, mixed precision. 5-fold cross-validation grouped by patient record. The best epoch of each fold is chosen by validation balanced accuracy and the top 3 checkpoints are kept. The settings follow Wang et al. (2021) and Malleswari et al. (2024).

**Evaluation.** Balanced accuracy is the main score because most windows are noisy (always guessing noisy gives 80% accuracy but only 0.50 balanced accuracy). Also reported: AUROC, F1, precision, recall per noise level, and the arrhythmia error (share of clean arrhythmia windows wrongly flagged as noisy).

## Code

| File | What it does |
|---|---|
| `ecg_sqa_pipeline.py` | Builds the 5 second clean and noisy windows, the folds and the shards |
| `rp_images.py` | Recurrence plot images and the RP scale constant |
| `convert_images.py` | Turns every shard into CWT, GAF and RP images |
| `ecg_train.py` | Shared code: data loading, models, metrics, training loop |
| `baseline_train.py` | 5-fold training of one model on one image type |
| `test_baseline.py` | Evaluates the saved fold checkpoints on the test set |

## Setup

1. Clone the repo

```
$ git clone <repo-url>
$ cd <repo-folder>
```

2. Install dependencies

```
pip install numpy pandas scipy scikit-learn wfdb torch torchvision ssqueezepy
```

3. Prepare datasets

Download the raw datasets from PhysioNet and place them under the following paths before running scripts:

```
data/raw/mitdb/
data/raw/nstdb/
```

* Set `project_root` at the top of the scripts to your own project folder.
* The training and test scripts read `data` by default, so set `DATA_NAME=data_5s` for the 5 second data.

4. Run preprocessing

Clean + noisy 5 second windows, folds and shards

```
python ecg_sqa_pipeline.py
```

* Writes to data_5s/processed/ and never touches data/
* Reuses the existing train_cv_folds.csv by default (use --new-folds to build new folds)
* Processing choices are saved in pipeline_config.json

RP, CWT and GAF image generation

```
python convert_images.py
```

* Output: data_5s/images/ (one .npy per shard and image type)
* Skips shards that are already done, so an interrupted run can be restarted

## Training

Example:

```
DATA_NAME=data_5s python baseline_train.py --model alexnet --representation cwt --tag _5s
```

* Models: resnet50, alexnet, squeezenet. Image types: gaf, cwt, rp
* Trains 5 folds (validation fold = a group of patient records), saves the top 3 checkpoints per fold
* Best epoch is selected by validation balanced accuracy
* On the cluster use the sbatch version, for example `DATA_NAME=data_5s sbatch baseline.sh alexnet cwt --tag _5s`

## Evaluation

Example:

```
DATA_NAME=data_5s python test_baseline.py --model alexnet --tag _5s
```

* Evaluates the top-1 checkpoint of every fold on the test set (new patients) for all three image types
* Metrics: balanced accuracy (main), AUROC, F1, precision, recall, clean recall and recall per noise level, arrhythmia error (all except AUROC were computed at a threshold of 0.5)
* Results are reported as the mean over the five fold models

## Pipeline Overview

```
1. Raw MIT-BIH ECG + NSTDB electrode motion noise

2. Band-pass filter (0.5-50 Hz) -> 5 second windows, no overlap

3. Add noise at 12, 6, 0, -6 dB (disjoint noise intervals per fold and for test) -> z-score -> shards

4. Image generation: RP, CWT, GAF (224 x 224)

5. 5-fold training grouped by patient record, one CNN per image type (AlexNet, SqueezeNet)

6. Best epoch by validation balanced accuracy, top 3 checkpoints per fold

7. Evaluation on the test records (new patients) with the top-1 checkpoint of each fold
```

## Limitations

- One synthetic noise type (electrode motion from a single NSTDB recording, added to clean MIT-BIH ECG), so this is not noise-session-independent validation.
- GAF is only 32 x 32, which may be part of why it scores lower.
- One training run per fold, and the test set is now used as a development set for future work.

## Future work

Other noise types and real recordings, larger GAF images, deeper models such as ResNet, tuning the decision threshold, and a smaller CNN (pruning, quantization) tested on an edge device such as a Raspberry Pi.

## References

- Moody, G. B., & Mark, R. G. (2001). The impact of the MIT-BIH Arrhythmia Database. *IEEE Engineering in Medicine and Biology Magazine, 20*(3), 45-50.
- Moody, G. B., Muldrow, W. E., & Mark, R. G. (1984). A noise stress test for arrhythmia detectors. *Computers in Cardiology, 11*, 381-384.
- Krizhevsky, A., Sutskever, I., & Hinton, G. E. (2012). ImageNet classification with deep convolutional neural networks. *Advances in Neural Information Processing Systems, 25*.
- Iandola, F. N., et al. (2016). SqueezeNet: AlexNet-level accuracy with 50x fewer parameters and <0.5MB model size. arXiv:1602.07360.
- Wang, T., et al. (2021). Automatic ECG classification using continuous wavelet transform and convolutional neural network. *Entropy, 23*(1), 119.
- Malleswari, P. N., et al. (2024). Deep learning-assisted arrhythmia classification using 2-D ECG spectrograms. *EURASIP Journal on Advances in Signal Processing, 2024*, 104.
- Huerta Herraiz, A., et al. (2020). A deep learning approach for featureless robust quality assessment of intermittent atrial fibrillation recordings from portable and wearable devices. *Entropy, 22*(7), 733.

The full reference list is in the project report.
