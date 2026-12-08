# SCASopt-LMF

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
[![Python 3.9](https://img.shields.io/badge/Python-3.9-blue.svg)](https://www.python.org/downloads/release/python-3922/)
[![Journal: IEEE Access](https://img.shields.io/badge/Journal-IEEE%20Access-00629B.svg)](https://doi.org/10.1109/ACCESS.2026.3761312)
[![DOI](https://img.shields.io/badge/DOI-10.1109%2FACCESS.2026.3761312-blue.svg)](https://doi.org/10.1109/ACCESS.2026.3761312)

**Superpixel-Based Crown Apex Suitability Surface with Local Maximum Filtering for Individual Treetop Detection in High-Resolution UAV RGB Orthophotos**

This repository provides the Python implementation of SCASopt-LMF for individual treetop detection in high-resolution UAV RGB orthophotos. The framework selects site-specific SLIC, SCAS-weight, and LMF parameters using calibration crown polygons. Karadere (Türkiye) and Perm (Russia) were evaluated independently in the accompanying article.

## Code and final parameter availability

- **Implementation:** [`scasopt_lmf.py`](scasopt_lmf.py), with a minimal Jupyter entry point [`run_scasopt_lmf.ipynb`](run_scasopt_lmf.ipynb).
- **Final calibrated configurations:** [`configs/final_parameters.json`](configs/final_parameters.json) (full-precision seven-component SCAS weights, SLIC and LMF parameters, reference counts and reported performance) and [`configs/final_parameters.csv`](configs/final_parameters.csv) (tabular export).
- **Parameter verification:** `python verify_final_parameters.py` checks the saved weight-bank hash, selected weight vectors, and JSON/CSV agreement.

### Manuscript-reported final configurations

| Setting | Karadere | Perm |
| --- | ---: | ---: |
| Target number of SLIC superpixels | 35,345 | 50,958 |
| SLIC compactness | 20 | 20 |
| SLIC Gaussian sigma | 0.5 | 1.5 |
| Actual SLIC superpixels | 31,931 | 61,713 |
| Mean equivalent superpixel diameter | 0.631 m | 0.454 m |
| LMF radius | 1.60 m | 1.80 m |
| Calibration F1 | 0.8339 | 0.8129 |
| Internal-validation F1 | 0.8980 | 0.8037 |
| Final-test F1 | 0.8460 | 0.8082 |

The seven final SCAS component weights for each area are supplied at **full floating-point precision** in the linked parameter files, together with the shared weight-bank seed and the chosen zero-based candidate index. The published configurations are specific to the respective study areas and are not default parameters for new imagery.

## Repository structure

```text
SCASopt-LMF/
├── scasopt_lmf.py                 SCASopt-LMF implementation (calibration, detection and evaluation)
├── run_scasopt_lmf.ipynb          Minimal Jupyter entry point
├── verify_final_parameters.py     Verification of the final calibrated parameters
├── configs/
│   ├── final_parameters.json      Final calibrated configurations for Karadere and Perm
│   └── final_parameters.csv       Tabular export of the final configurations
├── requirements.txt               Python dependencies
├── CITATION.cff                   Citation metadata
└── LICENSE                        MIT License
```

## Required inputs

1. A georeferenced three-band RGB GeoTIFF (R, G, B band order) in a projected CRS with coordinates measured in metres.
2. Manually delineated individual tree crown polygons in GeoPackage (`.gpkg`) or ESRI Shapefile (`.shp`) format, with a valid CRS. The polygons are used for calibration and independent evaluation under the paper's spatial partition protocol.

Calibration requires both the RGB orthophoto and reference crown polygons. The dataset access conditions are summarized below.

## Setup and execution

The recorded experiment environment used Python 3.9.22. Install the dependencies in an isolated Python environment:

```bash
python -m pip install -r requirements.txt
python scasopt_lmf.py --self-test
python verify_final_parameters.py
```

Run the general algorithm on your own study area:

```bash
python scasopt_lmf.py --rgb /path/to/your_rgb.tif --crowns /path/to/your_crowns.gpkg --output results/your_study_area
```

The Jupyter entry point calls the same general implementation.

## SCASopt-LMF workflow

1. Establish a fixed 2 × 5 spatial partition. Calibration tiles: 1, 5, 9; internal validation: 3, 7; final test: 2, 4, 6, 8, 10. Assign complete crown polygons to tiles using an interior representative point.
2. Search SLIC target equivalent diameters of 0.50, 0.60, 0.70, 0.80, 1.00, 1.20, 1.50, 1.80, 2.10, and 2.40 m, then refine the four strongest scales for compactness values 5, 10, 20 and Gaussian sigma values 0.5, 1.0, 1.5.
3. Compute seven regional descriptors of crown-apex suitability: mean CIELAB L*, seven-neighbor mean L*, Crown Contrast Adequacy (CCA), Individual Brightness Advantage Estimate (IBAE), Normalized Boundary Proximity Index (NBPI), Background Variation Index (BVI), and Peak Prominence Index (PPI). Normalize and orient the components according to the manuscript.
4. Search a shared bank of 1,000 weight vectors (equal weights plus 999 Dirichlet vectors, random seed 424284), jointly with crown-scaled LMF neighborhoods; maximize pooled calibration F1.
5. Freeze all selected parameters, generate the SCASopt surface and individual treetop point detections, and evaluate on spatially separated validation and final-test polygons without additional fitting.

Expected outputs include `SCASopt.tif`, `seeds_final.gpkg`, `best_model.json`, `best_SCAS_weights.csv`, and held-out test metrics. The search over SLIC representations, 1,000 weight candidates and LMF radii can be computationally intensive.

This implementation covers the SCASopt-LMF calibration and detection workflow. The comparative benchmarks and diagnostic analyses presented in the article are reported separately.

## Citation

If you use this code or the SCASopt-LMF method in your research, please cite the associated journal article. GitHub's **Cite this repository** option is configured in [`CITATION.cff`](CITATION.cff) to prefer this article.

> S. G. Yel, E. Tunç Görmüş, and S. C. Kefauver, "Superpixel-Based Crown Apex Suitability Surface for Individual Treetop Detection in High-Resolution UAV RGB Orthophotos," *IEEE Access*, 2026, doi: [10.1109/ACCESS.2026.3761312](https://doi.org/10.1109/ACCESS.2026.3761312).

```bibtex
@article{Yel2026SCASoptLMF,
  author  = {Yel, Sude G{\"u}l and Tun{\c{c}} G{\"o}rm{\"u}{\c{s}}, Esra and Kefauver, Shawn Carlisle},
  title   = {Superpixel-Based Crown Apex Suitability Surface for Individual Treetop Detection in High-Resolution {UAV} {RGB} Orthophotos},
  journal = {IEEE Access},
  year    = {2026},
  doi     = {10.1109/ACCESS.2026.3761312},
  note    = {Early Access}
}
```

## Data availability

The Karadere RGB orthophoto and associated reference crown annotations cannot be publicly distributed due to data-sharing restrictions. The Perm dataset, including UAV RGB imagery and field inventory data, is publicly available through the dataset repository provided by Dubrovin et al. (2024): https://www.kaggle.com/datasets/sentinel3734/tree-detection-lidar-rgb. The study-specific reference crown polygons and tile assignments for Perm are not included in the public project repository.

## Acknowledgment

The authors gratefully acknowledge the Trabzon Regional Directorate of Forestry and Hayrettin Küçükali, M.Sc., for their valuable support in providing access to the Karadere RGB orthophoto data used in this study. The authors also acknowledge Ivan Dubrovin, Clement Fortin, and Alexander Kedrov for making the open Perm dataset available for research use, and Space Technologies and Services Center, Ltd., Perm, Russia, for the collection and processing of the data.

The authors further acknowledge COST (European Cooperation in Science and Technology), particularly Action CA17134, “Optical Synergies for Spatiotemporal Sensing of Scalable Ecophysiological Traits” (SENSECO), and Action CA22136, “Pan-European Network of Green Deal Agriculture and Forestry Earth Observation Science” (PANGEOS), for providing valuable opportunities for scientific networking and knowledge exchange relevant to this research.

## License

The source code in this repository is made available under the [MIT License](LICENSE).
