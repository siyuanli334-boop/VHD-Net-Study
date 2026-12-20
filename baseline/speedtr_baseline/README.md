# SPEED-TR baseline 

Research-only baseline for our 5-fold valvular heart disease benchmark. The backbone, patch embedding and tabular fusion are kept as described in the original framework; only the classification head was replaced, swapping the single-task TR classifier for the shared ordinal valve head (5 valves x 3 cut points) used by every baseline in this study. Not for clinical use.


## Provenance

Architecture follows the SPEED-TR framework:

> SPEED-TR: a self-distilled and pre-trained transformer model for enhanced ECG
> detection of tricuspid regurgitation. *npj Digital Medicine* **8** (2025).
> https://doi.org/10.1038/s41746-025-02011-4

The reference implementation (<https://github.com/fwaiaccount/MTECG-SPEED-TR>)
carries no license, so no files from it are redistributed here. For reuse beyond
reproducing our benchmark, obtain permission from the original authors.


Research use only. Not a medical device. Do not use for clinical decision-making.
