# Potato Leaf Disease Classification with YOLO11 (Early Blight, Late Blight, Healthy)

[![Live explorer](https://img.shields.io/badge/Live%20explorer-GitHub%20Pages-1F3A8A)](https://nishthaakalia.github.io/potato-leaf-disease-yolo11/)
![Python](https://img.shields.io/badge/Python-3.10%2B-0F1B3D)
![Ultralytics YOLO11](https://img.shields.io/badge/Ultralytics-YOLO11n--cls-E8B04A)
![Test top-1](https://img.shields.io/badge/held--out%20test%20top--1-99.69%25-8B1E2D)
[![License: MIT](https://img.shields.io/badge/License-MIT-F6EEDC)](LICENSE)

A **computer vision project for plant disease detection**. It fine-tunes the **YOLO11 nano image classifier** (Ultralytics) on the potato classes of the public **PlantVillage** dataset to tell **early blight**, **late blight** and **healthy** potato leaves apart. Before training it checks the images for near-duplicate leakage and uses a group-aware train/validation/test split. It reports metrics on a **held-out test set** and explains predictions with **Grad-CAM** heatmaps.

> Computer vision project completed during the **IIT Ropar × NIELIT Ropar 6-Month Industrial Training and Certification Program in AI & ML**.

**[Open the interactive explorer →](https://nishthaakalia.github.io/potato-leaf-disease-yolo11/)**

## Results (from `python run.py`, seed 42, CPU)

| Metric | Value |
|---|---|
| Held-out test top-1 accuracy | **99.69%** (322 of 323 images) |
| Test macro-F1 | **0.998** |
| Validation top-1 (final epoch) | 99.69% |
| CPU inference | 4.5 ms per image |
| Full pipeline runtime | 67 s (5 epochs, 224 px) |

| Class | Precision | Recall | F1 | Test images |
|---|---|---|---|---|
| Early blight | 0.993 | 1.000 | 0.997 | 150 |
| Healthy | 1.000 | 1.000 | 1.000 | 23 |
| Late blight | 1.000 | 0.993 | 0.997 | 150 |

The only test error was one late-blight leaf predicted as early blight (74.3% confidence). You can see it in the explorer's gallery under "Misclassified only".

![Results dashboard: KPIs, training curve, confusion matrix](docs/screenshots/results.png)

![Test-set predictions with Grad-CAM overlays](docs/screenshots/gallery_gradcam.png)

## What the pipeline does

1. **Fetch**: sparse-clones only the three potato folders from the public PlantVillage-Dataset GitHub mirror, pinned to commit `7f7ecc7` (about 40 MB).
2. **Leakage audit**: computes a 64-bit difference hash (dHash) for each of the 2,152 images and groups near-duplicates with Hamming distance ≤ 4 using union-find. It found 1 near-duplicate pair.
3. **Group split**: makes a stratified 70/15/15 split (train 1,506 / val 323 / test 323) so that **no near-duplicate group crosses splits** (0 crossing groups).
4. **Train**: fine-tunes ImageNet-pretrained `yolo11n-cls.pt` for 5 epochs at 224 px with Ultralytics defaults, seed 42, deterministic, on CPU.
5. **Evaluate**: runs the held-out test set once, then writes the confusion matrix, per-class precision/recall/F1 and inference latency.
6. **Explain**: computes Grad-CAM on the last backbone block (C2PSA, 7×7 grid) for 16 test images.
7. **Publish**: writes `outputs/results.json`, figures in `outputs/figures/`, and `web/data.js` for the static explorer.

## Quickstart

```bash
git clone https://github.com/nishthaakalia/potato-leaf-disease-yolo11
cd potato-leaf-disease-yolo11
pip install -r requirements.txt
python run.py          # ~1-2 minutes on a laptop CPU
pytest -q              # dHash, grouping, split integrity and results consistency
python web/build_site.py && python -m http.server   # then open http://localhost:8000
```

## Repository layout

```
run.py                     end-to-end pipeline
src/potatocv/data.py       fetch, dHash, near-duplicate grouping, group split
src/potatocv/gradcam.py    Grad-CAM for Ultralytics classification models
outputs/                   results.json and figures from the run
web/, index.html           static GitHub Pages explorer (vanilla JS, SVG charts)
tests/                     pytest suite
```

## Limitations

- PlantVillage photos show single leaves on plain backgrounds under controlled light. Accuracy on field photos will be lower, so treat this as a benchmark result, not field performance.
- Healthy has only 152 images (23 in test), so its per-class metrics are uncertain.
- The results come from one seed and one split. The validation accuracy moves between 97.2% and 99.7% across epochs.
- The Grad-CAM grid is 7×7, so heatmaps show coarse regions, not lesion outlines.

## Data and licences

- **Data**: PlantVillage potato subset. The PlantVillage leaf images are published under **CC0 1.0** on Mendeley Data ([doi:10.17632/tywbtsjrjv.1](https://doi.org/10.17632/tywbtsjrjv.1)). This repo fetches them at run time and does not redistribute them.
- **Model library**: [Ultralytics YOLO11](https://github.com/ultralytics/ultralytics) is AGPL-3.0. Trained weights are not committed. If you redistribute weights or a service built on them, check the Ultralytics licence terms.
- **Code**: MIT © Nishtha Kalia. See [LICENSE](LICENSE) and [CITATION.cff](CITATION.cff).

## Related research and computer vision projects

Also completed during the IIT Ropar × NIELIT Ropar AI & ML programme:

| Project | What it shows |
|---|---|
| [Brain Tumour MRI Classification](https://github.com/nishthaakalia/brain-tumor-mri-classification) · [demo](https://nishthaakalia.github.io/brain-tumor-mri-classification/) | Leakage-aware, calibrated, explainable EfficientNet-B0 on 4-class brain MRI |
| [BEED EEG Seizure-Type Study](https://github.com/nishthaakalia/beed-ml-study) · [demo](https://nishthaakalia.github.io/beed-ml-study/) | Provenance audit and leakage-aware benchmark on an EEG epilepsy dataset |
| [Pan-Cancer Tumour-Type Classification](https://github.com/nishthaakalia/pan-cancer-classification) · [demo](https://nishthaakalia.github.io/pan-cancer-classification/) | Leakage, calibration and conformal reliability on TCGA RNA-Seq |

**Nishtha Kalia** · [GitHub profile](https://github.com/nishthaakalia) · [Portfolio](https://nishthaakalia.github.io/)

<sub>Keywords: potato leaf disease detection, plant disease classification, YOLO11 classification, Ultralytics, PlantVillage, early blight, late blight, Grad-CAM, explainable AI, agriculture AI, deep learning, transfer learning, computer vision portfolio project.</sub>
