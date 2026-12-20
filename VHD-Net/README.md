# VHD-Net

ECG-only detector of valvular heart disease (VHD) that predicts ordinal severity
(none / mild / moderate / severe) for five valves from a 10 s, 12-lead recording
plus seven routine tabular features. Research use only; not a medical device.

## Architecture

Three branches, each projected to 128-d, fused by a 1-layer transformer, then a
shared ordinal head:

- **Time branch**: 1D CNN over `(12, 2500)` with five residual blocks, each
  followed by a multi-block dual-graph adapter (leads + time nodes), global
  average pooled to 128-d.
- **Spectral branch**: per-lead STFT (`n_fft=128`, `hop=32`), complex-valued 1x1
  mixing with SE recalibration, one depthwise-separable conv per cardiac phase
  (4 phases), concatenated and projected to 128-d.
- **Tabular branch**: `Linear(7 -> 128)` on z-scored age, sex, ventricular rate,
  atrial rate, PR interval, QRS duration and QTc.
- **Fusion**: the three 128-d vectors form 3 tokens, LayerNorm, one
  `TransformerEncoderLayer` (`d_model=128`, 4 heads, FFN 512), flatten to 384-d.
- **Head**: `OrdinalValveHead(384)` -> `(B, 5, 3)` CUT logits with monotone
  (CORAL-style) cut biases; `sigmoid(..., 1)` = moderate-or-greater.
- **Composite endpoint**: VHD probability = noisy-or over the five valve
  probabilities (inference only, not trained).

Parameters: 952,598.



## Performance

5-fold cross-validation, moderate-or-greater (mean over folds):

| Target | AUROC | AUPRC |
|---|---|---|
| VHD (composite) | 0.824 | 0.499 |
| AS | 0.881 | 0.340 |
| AR | 0.733 | 0.041 |
| MR | 0.826 | 0.269 |
| TR | 0.836 | 0.325 |
| PR | 0.828 | 0.050 |

## Data and weights

Trained on EchoNext v1.1.0 under the *PhysioNet Restricted Health Data License
1.5.0* (DOI: 10.13026/3ykd-bf14). No patient data are included. Checkpoints are
released only to researchers who already hold EchoNext access, on request to the
corresponding author, and may not be redistributed.


## Citation

Please cite the accompanying paper and the dataset:

```bibtex
@article{echonext,
	author = {Elias, Pierre and Finer, Joshua},
	title = {{EchoNext: A Dataset for Detecting Echocardiogram-Confirmed Structural Heart Disease from ECGs}},
	journal = {{PhysioNet}},
	year = {2025},
	month = sep,
	note = {Version 1.1.0},
	doi = {10.13026/3ykd-bf14},
	url = {https://doi.org/10.13026/3ykd-bf14}
}
```

Research use only. Not a medical device. Do not use for clinical decision-making.

