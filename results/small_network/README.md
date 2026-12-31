# Small PyTorch network

The network turns a clip into 128 numbers (an embedding). Two clips are compared
with the cosine similarity of their embeddings.

| Step | What it does |
|---|---|
| Input | log-mel spectrogram: 40 frequency bands every 10 ms, each centred over the clip to remove loudness |
| 3 convolution layers | 128 filters each, with batch normalization and ReLU; the last one sees about 150 ms of speech |
| Pooling | mean and standard deviation over time, so clips of any length give 256 numbers |
| Linear layer | 256 numbers to a 128-number embedding |

It has 157,952 parameters. The code is in `src/small_network.py`.

## Training

- The network learns to name the speaker of a random 2-second extract
  (cross-entropy loss, Adam, 40 epochs). The layer that names speakers is thrown away afterwards.
- Data: 14,547 clips from 1,166 training speakers, at most 50 clips per speaker.
- 129 other training speakers are held out. Their EER, on 2,000 pairs of their
  own, chooses the epoch to keep. The validation pairs play no part in training
  or in that choice.

![Training curves](training_curves.png)

Most of the progress on held-out speakers happens in the first 15 epochs. After that their
EER moves between 6% and 8% while the training loss keeps falling slowly. It does not rise again,
so there is no clear overfitting, but more epochs would bring little.

## Result

| Training run | EER | minDCF (normalized) | ROC AUC | EER, speaker-balanced |
|---|---|---|---|---|
| Seed 42 (the one in the comparison table) | 8.1% | 0.443 | 0.974 | 4.2% |
| Seed 1 | 7.9% | 0.557 | 0.975 | 4.5% |
| Seed 2 | 10.1% | 0.400 | 0.968 | 4.8% |
| SVM, for reference | 13.2% | 0.787 | 0.944 | 9.6% |

![ROC curves](roc.png)

All three runs beat the SVM. The runs differ by about 2 points, so a smaller gap
between two networks should not be read as a real improvement. Seeds 1 and 2 change
the starting weights and the order of the clips, with the same training and held-out speakers.

## Limits

- The network saw more data than the baselines: up to 50 clips per training speaker,
  against the 6,000 training pairs for logistic regression and SVM. The gain
  comes from the model and the extra data together; they were not measured separately.
- The limits of the validation pairs listed in `../baselines/README.md` also apply here.
  In particular, one speaker supplies 28.8% of the same-speaker pairs.
- Tested on Common Voice clips only, not on demo app recordings.

## Reproduce

Needs the same `records.csv` and `pairs.csv` as the baselines, and their saved results.

```bash
.venv/bin/python -m src.train_network
```

It uses the GPU when there is one. On a GTX 1660 Ti, training takes under 3 minutes, after
about 5 minutes to prepare the spectrograms the first time (a 1.4 GB cache in
`data/processed/`). GPU runs can differ slightly. The trained network is
saved in `checkpoints/`; neither is committed.
