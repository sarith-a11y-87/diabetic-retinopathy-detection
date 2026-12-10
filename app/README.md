---
title: Diabetic Retinopathy Stage Detection
emoji: 🔬
colorFrom: blue
colorTo: indigo
sdk: gradio
sdk_version: 6.29.0
python_version: '3.13'
app_file: app.py
pinned: false
license: mit
---

# Diabetic Retinopathy Stage Detection

EfficientNet-B3 with transfer learning, grading retinal fundus images on the
5-point ICDR scale (0 = No DR to 4 = Proliferative DR).

Trained on APTOS 2019 (3,662 images). Includes CLAHE-based preprocessing,
Grad-CAM interpretability and optional test-time augmentation.

**Not a medical device.** University coursework prototype, for demonstration
only.

---

## Deploying this Space

Upload three files to a new Gradio Space:

| File | Source |
|------|--------|
| `app.py` | this folder |
| `requirements.txt` | this folder |
| `best_dr_model.pth` | `../models/` |

Settings: **Internet = On** (needed by pip and the timm import).

The `sdk_version` above must match what the platform installs. Do **not** pin
`gradio` in `requirements.txt` — the two conflict and the build fails.
