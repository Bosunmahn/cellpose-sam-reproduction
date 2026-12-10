# Are Cellpose-SAM's outlines accurate enough to measure cell growth?

Code, results and figures for a course project that (1) reproduces the main accuracy and robustness results of the Cellpose-SAM paper and (2) adds two new tests: noise and blur combined, and cell growth measured on LIVECell time-lapse images.

Paper reproduced: Pachitariu M, Rariden M, Stringer C. *Cellpose-SAM: superhuman generalization for cellular segmentation.* bioRxiv (2025). doi:10.1101/2025.04.28.651001 (preprint).

## Summary of results

All values are means over images at an intersection-over-union threshold of 0.5.

| Reproduction (68-image Cellpose test set) | Paper | This work |
|---|---|---|
| Cellpose-SAM error rate | 0.163 | 0.161 |
| Cellpose 3 (cyto3) error rate | 0.292 | 0.327 |
| Cellpose-SAM average precision | not printed | 0.854 |
| cyto3 average precision | not printed | 0.760 |

| Invariance and robustness (average precision) | Cellpose-SAM | cyto3 |
|---|---|---|
| Channel order (RGB, BRG, GBR, random) | 0.85 to 0.86 | not run |
| Cell diameter 10 / 15 / 30 / 60 / 90 px | 0.72 / 0.80 / 0.85 / 0.84 / 0.78 | 0.18 / 0.63 / 0.79 / 0.63 / 0.32 |
| Noise low / medium / high | 0.74 / 0.70 / 0.49 | 0.44 / 0.29 / 0.02 |
| Pixel size low / medium / high | 0.81 / 0.67 / 0.29 | 0.74 / 0.41 / 0.12 |
| Blur low / medium / high | 0.74 / 0.59 / 0.31 | 0.60 / 0.42 / 0.17 |

New results:

- **Noise and blur together** (4 x 4 levels, 68 images). Cellpose-SAM stays at or above 0.5 average precision in 7 of 16 combinations, cyto3 in 2. With both at low / medium / high: 0.63 / 0.43 / 0.09 (cyto3 0.30 / 0.12 / 0.00).
- **Growth by number** (LIVECell test split, 1,512 images, 8 cell lines). Cellpose-SAM counted 68 to 91% of the human count. Growth rates from its counts correlate with the human-derived rates at r = 0.997 and rank the cell lines identically, but are 5 to 16% low.
- **Growth by size.** Per-image median cell area agrees with the human outlines (r = 0.98). Huh7 cells do not increase in number (1.0 times) while their median area rises 1.8 times; MCF7 increases 8.7 times in number while its cells shrink to 0.67 times.

Caveat: the paper lists the LIVECell training split among Cellpose-SAM's training data. Only the held-out test split is used here, so the growth results test new images of familiar cell lines, not unseen data.

## What is in this repository

```
cptest/
  run_sam.py, run_cyto3.py, run_aug.py   run Cellpose-SAM, cyto3 and the 2021 cyto model on the test set
  scores_sam.json, scores_cyto3.json, scores_aug.json   per-image counts and scores from those runs
  make_fig2de.py, make_fig2g.py          accuracy violins and example segmentations (paper Fig. 2d, e, g)
  fig3/
    degrade.py                           channel shuffling, resizing, noise, blur, downsampling
    run_fig3.py, plot_fig3.py            invariance and robustness tests (paper Fig. 3a to e)
    run_grid.py, plot_grid.py            noise and blur combined (new)
    results_*.json, grid_*.json, *summary.json   per-image and summary results
  remote/
    livecell_count.py                    run Cellpose-SAM on the LIVECell test images
    human_area.py                        counts and cell areas from the LIVECell annotations
    strip.py, gen_ex.py                  example images for the figures
  livecell/
    counts_all.json, human_area.json     per-image model and human counts and areas
    growth_summary.json, size_summary.json
  plot_growth.py, plot_size.py           growth-rate and cell-size figures (new)
  livecell_test_index.json               index of the LIVECell test images used
  figures/                               the figures produced by the plotting scripts
```

## Data (not included)

The image data belongs to its authors and is not redistributed here.

- **Cellpose test set:** from cellpose.org. Place the `*_img.png` and `*_masks.png` files in `cptest/data/test/`.
- **LIVECell:** Edlund C, et al. *LIVECell: a large-scale dataset for label-free live cell segmentation.* Nature Methods 18, 1038-1045 (2021). doi:10.1038/s41592-021-01249-6. Test images and the test COCO annotation file are needed for the scripts in `cptest/remote/`.

## Software

- Cellpose 4.0.8 (the `cpsam` model) for Cellpose-SAM
- Cellpose 3.1.1.2 (the `cyto3` and `cyto` models) in a separate environment
- Python with numpy, scipy, scikit-image, opencv, Pillow, matplotlib
- Runs were done on an Apple M4 Mac mini (MPS acceleration for Cellpose-SAM)

## Running

The scripts were written as working scripts and keep the paths they were run with.

- Scripts whose paths start with `cptest/` (`run_*.py` and everything in `fig3/`) are run from the repository root, for example `python cptest/fig3/run_fig3.py sam`.
- `make_fig2*.py`, `plot_growth.py` and `plot_size.py` are run from inside `cptest/`.
- The scripts in `remote/` were run on the machine holding the LIVECell images, from a folder containing `livecell/`.
- Plotting scripts write to `cptest/slides/img/`; copies of the outputs are in `cptest/figures/`.

The included JSON files hold every number reported above. The plotting scripts also draw example image tiles, so they need the image data and the example outputs written by the run scripts.

## Not reproduced

The paper's image-restoration and CellSAM comparisons and its fine-tuning experiments (Figs. 4 and 5) are outside the scope of this project. Agreement with the paper's Fig. 3 was judged against the published curves, since the paper does not print those values.
