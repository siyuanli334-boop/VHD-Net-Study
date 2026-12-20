# Columbia mini-model baseline (ResNet1dWithTabular)

Research-only baseline for our 5-fold valvular heart disease benchmark. The backbone, input pipeline and tabular fusion are kept unchanged; only the classification head was replaced, swapping the original SHD classifier for the shared ordinal valve head (5 valves x 3 cut points) used by every baseline in this study. Not for clinical use.


## Provenance

Architecture follows the Columbia mini-model released with:

> Poterucha TJ, Jing L, Ricart RP, et al. Detecting structural heart disease
> from electrocardiograms using AI. *Nature* **644**, 221–230 (2025).
> https://doi.org/10.1038/s41586-025-09227-0

The official implementation (<https://github.com/PierreElias/IntroECG>) carries
no license, so no files from it are redistributed here. For reuse beyond
reproducing our benchmark, obtain permission from the original authors.




Research use only. Not a medical device. Do not use for clinical decision-making.
