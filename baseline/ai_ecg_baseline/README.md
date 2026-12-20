# AI-ECG baseline (ResNet1D + tabular + ordinal head)

Research-only baseline for our 5-fold valvular heart disease benchmark. The ResNet1D backbone (Ribeiro et al., 2020) is kept unchanged; we only add a tabular branch and the shared ordinal valve head, with the single-lead input expanded to 12 leads. Not for clinical use.

## Provenance

Adapted for this benchmark from:

> Ribeiro AH, Ribeiro MH, Paixão GMM, et al. Automatic diagnosis of the 12-lead ECG using a deep neural network. *Nature Communications* **11**, 1760 (2020). https://doi.org/10.1038/s41467-020-15432-4

The original implementation (<https://github.com/antonior92/automatic-ecg-diagnosis>) is distributed under the MIT License, reproduced in full in `LICENSE` in this directory:

> MIT License. Copyright (c) 2020 Antonio Horta Ribeiro.

Research use only. Not a medical device. Do not use for clinical decision-making.
