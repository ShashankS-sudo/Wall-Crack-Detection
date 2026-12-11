# CRACK VISION

**Multi-Surface Crack Detection and Measurement System (Traditional Digital Image Processing Phase)**

CRACK VISION identifies, highlights, analyzes, and measures cracks across concrete structures, building walls/plaster, asphalt pavements, and structural surfaces.

> **Current Phase Scope**: Per project instructions, this implementation uses **pure Traditional Digital Image Processing** and **mathematical geometric formulas** from Liu (2022) (*Advances in Multimedia*, Article ID 1037716). No AI/ML or deep learning models are active in this phase; the `predict(image) -> segmentation_mask` contract is implemented cleanly via multiscale DIP so a U-Net model can be plugged in later when requested.

---

## Implemented Mathematical Formulas (Liu 2022, Page 6)

1. **Morphological Skeletonization — Eqs. (16)–(18)**
   - $S(A) = \bigcup_{k=1}^{K} S_k(A)$
   - $S_k(A) = (A \ominus kB) - ((A \ominus kB) \circ B)$
   - $K = \max\{k \mid A \ominus kB \neq \emptyset\}$
2. **Linear Crack Length**
   - $L = \mu \cdot l$, where $l$ is the refined skeleton pixel count and $\mu$ is the calibration factor ($\mu = 0.92\text{ mm/px}$ in the paper's dataset, user-calibrated via ruler, or $1.0\text{ px}$ when uncalibrated).
3. **Split-Skeleton Vertical Line Width — Eqs. (19)–(20)**
   - $d = \sqrt{(x_1 - x_2)^2 + (y_1 - y_2)^2}$ across perpendicular edge intersections $A(x_1, y_1)$ and $B(x_2, y_2)$
   - $d_{\min} = \min(d_i)$, $d_{\max} = \max(d_i)$
4. **Unrefined Crack Pixel Area & Average Width — Eq. (21)**
   - $E = \sum_{x=1}^{M} \sum_{y=1}^{N} f(x, y)$
   - $d_{\text{avg, px}} = E / l$, $d_{\text{avg}} = \mu \cdot (E / l)$
5. **Mesh / Network Crack Circumscribed Area — Eq. (22)**
   - $S = \mu^2 (X_2 - X_1) \times (Y_2 - Y_1)$

---

## Project Structure

```text
CRACK_VISION/
├── image_processing/
│   ├── preprocessing.py      # Resize, grayscale, Morphological/Retinex illumination, glare clamp, CIELAB stain veto, CLAHE
│   ├── crack_detector.py     # Multiscale Black-Hat + Frangi + Log-Gabor phase congruency + Local SNR + MAD hysteresis
│   └── postprocessing.py     # Morphology, periodic grid suppression, T-junction bridging, spur pruning, Eqs. (16)-(18) skeleton
├── steger_detection/
│   ├── steger_ridge.py       # Integral-image contrast/SNR, Steger sub-pixel Hessian valley, dual-wall symmetry & sharpness gate
│   ├── minimal_path.py       # A* bounded minimal-path linking (endpoint & T-junction) and edge-to-edge width fill
│   └── detector.py           # Steger + Minimal-Path predict(image) interface
├── analysis/
│   ├── incipient_risk.py     # Structure-tensor coherence, sub-threshold proto-cracks, crazing density & spalling halos
│   ├── propagation.py        # Crack-tip forward-cone trajectories & coalescence risk alerts
│   └── temporal_growth.py    # ORB/SIFT + RANSAC homography alignment & T1->T2 growth tracking
├── measurement/
│   ├── calibration.py        # Pixel mode, paper default (0.92 mm/px), 2-point ruler, 4-point perspective homography
│   └── crack_measurement.py  # Eqs. (19)-(22), Euclidean diagonal arc-length, severity bands & risk scoring
├── scripts/
│   └── benchmark_dataset.py  # Real-dataset throughput/ablation & synthetic GT precision/recall/IoU audit
├── app/
│   ├── ui.py                 # Sidebar controls, calibration UI & built-in synthetic test samples
│   ├── results.py            # Measurement overlay, potential-development overlay & formula breakdown
│   └── report_generator.py   # Pandas CSV (geometry + risk) & PNG export
├── model/                    # Deferred (U-Net placeholder)
├── training/                 # Deferred (Training scripts placeholder)
├── dataset/                  # Dataset & masks folder
├── outputs/                  # Generated outputs
├── tests/                    # Unit, integration, potential-development & benchmark tests
├── streamlit_app.py          # Main Streamlit entry point
└── requirements.txt
```

---

## Windows Setup & Running Instructions

1. Open PowerShell in `D:\DIP Project\CRACK_VISION`:
   ```powershell
   cd "D:\DIP Project\CRACK_VISION"
   ```
2. Install dependencies (if not already installed):
   ```powershell
   python -m pip install -r requirements.txt
   ```
3. Run the automated test suite:
   ```powershell
   python -m pytest -v
   ```
4. Run the reproducible DIP benchmark & synthetic ground-truth audit:
   ```powershell
   python -m scripts.benchmark_dataset --limit 8 --ablation --synthetic-eval
   ```
5. Launch the Streamlit web application:
   ```powershell
   python -m streamlit run streamlit_app.py
   ```
