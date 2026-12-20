# VHD-Net: ECG detection of valvular heart disease

Code for detecting valvular heart disease (VHD) from 12-lead ECG and seven
routine tabular features, together with the external baselines used in our
5-fold benchmark. Research use only; not a medical device.

## Contents

```
VHD-Net/                     proposed model (architecture only)
train/                       training / evaluation script + config
baseline/
  Columbia mini-model_baseline/
  speedtr_baseline/
  ai_ecg_baseline/
  resnet34_baseline/
  transformer_baseline/
```

## Data availability

Experiments use EchoNext v1.1.0, distributed by PhysioNet under the *PhysioNet
Restricted Health Data License 1.5.0*. No waveforms, metadata, per-sample
predictions or probability dumps are included in this repository. Obtain access
from <https://physionet.org/content/echonext/> and prepare the fold cache
yourself.

## Model weights

Checkpoints trained on the restricted data are not included. They are released
only to researchers who already hold EchoNext access, on request to the
corresponding author, and may not be redistributed.

## Citation

Please cite the dataset (and the accompanying paper, once published):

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


## Disclaimer

Research use only. Not a medical device. Do not use for clinical
decision-making.
