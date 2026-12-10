# 🔬 Diabetic Retinopathy Stage Detection

**Automatically grading eye disease severity from a retinal photograph, using deep learning.**

[![Live Demo](https://img.shields.io/badge/🤗%20Live%20Demo-Hugging%20Face-yellow)](https://huggingface.co/spaces/sarithranathunge/diabetic-retinopathy-detection)
[![Accuracy](https://img.shields.io/badge/Accuracy-81.45%25-brightgreen)]()
[![QWK](https://img.shields.io/badge/QWK-0.8909-blue)]()
[![PyTorch](https://img.shields.io/badge/PyTorch-2.6-ee4c2c)]()
[![License](https://img.shields.io/badge/License-MIT-green)](LICENSE)

> **👉 [Try the live demo](https://huggingface.co/spaces/sarithranathunge/diabetic-retinopathy-detection)** — upload a retinal photo and see the grade, the confidence, and a heatmap of where the model looked.

> ⚠️ **Not a medical device.** This is a university coursework prototype. It has no regulatory approval and must never be used to make decisions about a real patient.

---

## 📖 Table of contents

| | Section | What you'll find |
|---|---|---|
| 1 | [What problem does this solve?](#1-what-problem-does-this-solve) | The disease, in plain English |
| 2 | [Results at a glance](#2-results-at-a-glance) | How well it works |
| 3 | [How it works — the big picture](#3-how-it-works--the-big-picture) | One diagram, whole system |
| 4 | [Step 1 — The data](#4-step-1--the-data) | Where the images come from |
| 5 | [Step 2 — Cleaning the images](#5-step-2--cleaning-the-images) | Making lesions visible |
| 6 | [Step 3 — Augmentation & balancing](#6-step-3--augmentation--balancing) | Teaching from limited data |
| 7 | [Step 4 — The model](#7-step-4--the-model) | Architecture explained |
| 8 | [Step 5 — Proving it works](#8-step-5--proving-it-works) | Controlled experiments |
| 9 | [Step 6 — Final evaluation](#9-step-6--final-evaluation) | The honest numbers |
| 10 | [Step 7 — Refinement](#10-step-7--refinement) | Uncertainty & calibration |
| 11 | [Two stories worth reading](#11-two-stories-worth-reading) | A bug, and a rejected "win" |
| 12 | [Repository structure](#12-repository-structure) | What's in each folder |
| 13 | [Reproducing this work](#13-reproducing-this-work) | Run it yourself |
| 14 | [Limitations](#14-limitations) | What it cannot do |

---

## 1. What problem does this solve?

**Diabetic retinopathy (DR)** is damage to the blood vessels at the back of the eye, caused by diabetes. It is the **leading cause of preventable blindness** in working-age adults.

The dangerous part is that it is **silent**. A patient can reach a severe stage with no symptoms at all — and by the time their vision is affected, the damage is usually permanent.

```mermaid
flowchart LR
    A["🩸 High blood sugar<br/>over many years"] --> B["Vessels weaken<br/>and leak"]
    B --> C["Vessels become<br/>blocked"]
    C --> D["Fragile new vessels<br/>grow and bleed"]
    D --> E["👁️ Vision loss<br/>(often permanent)"]
    style A fill:#fff3cd,stroke:#856404,color:#000
    style E fill:#f8d7da,stroke:#721c24,color:#000
```

### The solution: screen everyone, every year

That means examining **millions** of retinal photographs — far more than there are eye specialists to look at them. This project builds a system that grades those photos automatically, so that specialists see the urgent cases first.

### The five grades

Doctors grade DR on the **ICDR scale**, from 0 (healthy) to 4 (sight-threatening):

| Grade | Name | What the doctor sees | What happens next |
|:---:|---|---|---|
| **0** | No DR | Nothing abnormal | Re-check in 12 months |
| **1** | Mild | A few tiny bulges in vessels (microaneurysms) | Re-check in 12 months |
| **2** | Moderate | More bulges, small bleeds, yellow deposits | Re-check in 6 months |
| **3** | Severe | Widespread bleeding in all four quadrants | ➡️ Refer to specialist |
| **4** | Proliferative | Dangerous new vessels growing | 🚨 **Urgent referral** |

![Sample images from each class](results/figures/sample_images_per_class.png)
*Real retinal photographs from each of the five grades. The differences are genuinely subtle — this is a hard task even for trained humans.*

### 💡 One thing that shapes everything

The grades are **ordered**, not just different categories. Think of it like a thermometer, not like colours.

```mermaid
flowchart LR
    G0["0<br/>No DR"] --- G1["1<br/>Mild"] --- G2["2<br/>Moderate"] --- G3["3<br/>Severe"] --- G4["4<br/>PDR"]
    style G0 fill:#d4edda,stroke:#155724,color:#000
    style G1 fill:#fff3cd,stroke:#856404,color:#000
    style G2 fill:#ffe5b4,stroke:#856404,color:#000
    style G3 fill:#f8d7da,stroke:#721c24,color:#000
    style G4 fill:#f5c6cb,stroke:#721c24,color:#000
```

Guessing **2 when the truth is 3** is a small mistake — it changes a follow-up date.
Guessing **0 when the truth is 4** is a disaster — a patient goes blind.

Ordinary accuracy treats both as "one wrong answer". That is why this project uses a different main metric, explained in [Section 9](#9-step-6--final-evaluation).

---

## 2. Results at a glance

Tested on **550 images the model had never seen** during any part of development.

| Metric | Result | 95% confidence interval |
|---|:---:|:---:|
| **Accuracy** | **81.45%** | 78.00% – 84.73% |
| **Quadratic Weighted Kappa (QWK)** | **0.8909** | 0.8590 – 0.9181 |
| Weighted F1 | 0.8157 | — |
| Macro F1 | 0.6685 | 0.6125 – 0.7183 |
| Calibration error (ECE) | 0.0316 | — |

> 🏆 **For context:** the winning entries in the original Kaggle competition for this dataset reached QWK **0.90 – 0.93**. This is a single model, trained in **under 13 minutes** on a free GPU, with no ensembling.

<table>
<tr>
<td width="50%">

![Confusion matrix](results/figures/confusion_matrix.png)

</td>
<td width="50%">

**Reading the confusion matrix**

The diagonal is correct answers. Everything off the diagonal is a mistake.

Notice the mistakes cluster **right next to** the diagonal — **76% of all errors are off by just one grade**.

That is the clinically acceptable kind of mistake: it changes a follow-up interval, not a referral decision.

</td>
</tr>
</table>

### Performance by grade

| Grade | Precision | Recall | Test images | Confidence interval on recall |
|---|:---:|:---:|:---:|:---:|
| **No DR** | 0.971 | **0.974** | 271 | 0.948 – 0.990 ✅ narrow |
| Mild | 0.554 | 0.643 | 56 | 0.504 – 0.766 |
| Moderate | 0.786 | 0.733 | 150 | 0.655 – 0.802 |
| Severe | 0.448 | 0.448 | 29 | 0.265 – 0.643 ⚠️ very wide |
| Proliferative | 0.568 | 0.568 | 44 | 0.410 – 0.717 |

**The pattern is simple: performance tracks how many examples the model saw.** No DR had 271 test images and scores 0.97. Severe had 29 and scores 0.45.

This also means the Severe number is **imprecise**, not just low — with only 29 images, the true value could be anywhere from 27% to 64%. Fixing that needs more data, not a better model.

![Bootstrap confidence intervals](results/figures/bootstrap_confidence_intervals.png)
*Left: each grade's score with its uncertainty bar. Notice how the bar length depends almost entirely on the number of test images.*

---

## 3. How it works — the big picture

Think of it as a factory line. Raw photographs go in one end, a grade comes out the other.

```mermaid
flowchart LR
    A["📸 3,662 retinal<br/>photographs<br/>APTOS 2019"]

    subgraph PREP ["STEP 1-2 · Prepare"]
        direction TB
        B["Split data<br/>70 / 15 / 15"]
        C["Clean each image<br/>crop → enhance<br/>→ sharpen → resize"]
        B --> C
    end

    subgraph TRAIN ["STEP 3-4 · Teach"]
        direction TB
        D["Augment<br/>flip, rotate, brightness"]
        E["Balance classes<br/>show rare grades more"]
        F["EfficientNet-B3<br/>two-phase<br/>transfer learning"]
        D --> E --> F
    end

    subgraph CHECK ["STEP 5-7 · Verify"]
        direction TB
        G["Experiments<br/>did each choice help?"]
        H["Test once<br/>550 held-out images"]
        I["Uncertainty<br/>+ calibration"]
        G --> H --> I
    end

    J["🌐 Live web app<br/>grade + confidence<br/>+ heatmap"]

    A --> PREP --> TRAIN --> CHECK --> J

    style A fill:#e3f2fd,stroke:#1565c0,color:#000
    style J fill:#e8f5e9,stroke:#2e7d32,color:#000
    style F fill:#fff3e0,stroke:#e65100,color:#000
```

### The golden rule 🔒

```mermaid
flowchart LR
    subgraph USED ["✅ Used freely during development"]
        TR["Training set<br/>2,563 images<br/><i>model learns from these</i>"]
        VA["Validation set<br/>549 images<br/><i>every decision used these</i>"]
    end
    subgraph SEALED ["🔒 Sealed until the very end"]
        TE["Test set<br/>550 images<br/><i>opened exactly once</i>"]
    end
    style TR fill:#e8f5e9,stroke:#2e7d32,color:#000
    style VA fill:#e8f5e9,stroke:#2e7d32,color:#000
    style TE fill:#ffebee,stroke:#c62828,color:#000
```

The test set is the **exam paper**. Look at it even once while making decisions and it stops being a fair test. Every architecture choice, every hyperparameter, and every decision rule in this project was made using the validation set alone.

---

## 4. Step 1 — The data

### Choosing a dataset

Two public datasets exist for this problem. They were compared properly rather than picking the first one:

| | **APTOS 2019** ✅ | EyePACS 2015 |
|---|---|---|
| Images | 3,662 | 35,126 |
| Download size | ~9 GB | ~82 GB |
| Image format | **PNG (lossless)** | JPEG (lossy) |
| Label quality | Clinician-graded | Known labelling errors |
| Origin | Rural screening camps, India | US screening programme |
| Trainable on one free GPU | **Yes** | Marginal |

**Why lossless PNG matters so much here:** JPEG compression creates faint specks that are *the same size* as microaneurysms — the tiny dots that separate grade 0 from grade 1. Once they're in the file, nothing can tell them apart from real lesions.

### The imbalance problem

![Class distribution](results/figures/class_distribution.png)

| Grade | Images | Share |
|---|:---:|:---:|
| 0 — No DR | 1,805 | **49.3%** |
| 1 — Mild | 370 | 10.1% |
| 2 — Moderate | 999 | 27.3% |
| 3 — Severe | **193** | **5.3%** |
| 4 — Proliferative | 295 | 8.1% |

The largest class has **9.35× more** images than the smallest.

> ⚠️ **Why this one number shaped the whole project:** a lazy model could answer "No DR" to everything and score **49% accuracy** while being completely useless. Accuracy alone cannot be trusted here.

### Splitting the data

![Stratified split](results/figures/stratified_split_distribution.png)

The split is **stratified** — each piece keeps the same mix of grades as the whole. Verified numerically: proportions match across all three sets to within **0.2 percentage points**.

Without this, the rarest grade (193 images in total) could have landed unevenly and made the per-grade results meaningless.

---

## 5. Step 2 — Cleaning the images

A raw retinal photo is a dark circle on a black background with very subtle features. Six operations fix that.

```mermaid
flowchart LR
    A["📸 Raw<br/>e.g. 2048×1536"] --> B["1️⃣ Crop<br/>remove black frame"]
    B --> C["2️⃣ Resize<br/>→ 448×448"]
    C --> D["3️⃣ CLAHE<br/>boost local contrast"]
    D --> E["4️⃣ Denoise<br/>3×3 blur"]
    E --> F["5️⃣ Sharpen<br/>gentle unsharp mask"]
    F --> G["6️⃣ Resize<br/>→ 224×224"]
    G --> H["🧠 Into the<br/>neural network"]
    style C fill:#fff3e0,stroke:#e65100,color:#000
    style G fill:#fff3e0,stroke:#e65100,color:#000
    style H fill:#e8f5e9,stroke:#2e7d32,color:#000
```

![Full preprocessing progression](results/figures/preprocess_09_progression.png)
*The same image at each of the six stages, with pixel dimensions shown.*

### 🎯 The key insight: enhance **before** shrinking

The first version of this pipeline shrank to 224×224 first, then enhanced. **That is backwards**, and the arithmetic shows why:

```mermaid
flowchart TB
    subgraph WRONG ["❌ Wrong order"]
        W1["Microaneurysm<br/>= 8 pixels"] --> W2["Shrink to 224<br/>➡️ now 1 pixel"] --> W3["Enhance<br/>😞 sharpening a smudge"]
    end
    subgraph RIGHT ["✅ Correct order"]
        R1["Microaneurysm<br/>= 8 pixels"] --> R2["Enhance at 448<br/>😀 real structure"] --> R3["Shrink to 224<br/>detail survives"]
    end
    style W3 fill:#f8d7da,stroke:#721c24,color:#000
    style R3 fill:#d4edda,stroke:#155724,color:#000
```

The average source image is 2037 × 1541 pixels. Shrinking to 224 × 224 throws away about **90% of the pixels**. Enhancing after that point just sharpens an average of where the lesion used to be.

### Why contrast enhancement only touches brightness

**Colour carries the diagnosis.** Haemorrhages are red. Hard exudates are yellow-white. Cotton wool spots are pale grey. Telling them apart depends on hue.

So instead of boosting contrast in normal RGB (which shifts colours), the image is converted to **LAB colour space**, which separates *brightness* from *colour*. Contrast is boosted on brightness only, then converted back — colours stay exactly as the camera captured them.

![CLAHE before and after](results/figures/preprocess_03_clahe.png)
*Left: before. Middle: after CLAHE. Right: the brightness histogram, showing contrast spread across the full range.*

### Summary of the six techniques

| # | Technique | Setting | Why |
|---|---|---|---|
| 1 | Crop black border | threshold + contour | The frame carries no diagnostic information |
| 2 | Resize to working size | 448×448 | Enhance at high resolution first |
| 3 | **CLAHE** contrast | clip 2.0, tiles 8×8 | Reveal microaneurysms and exudates |
| 4 | Gaussian denoise | kernel 3×3 | Remove camera grain (5×5 was tested — too aggressive) |
| 5 | Unsharp mask | weight 0.6 | Restore edges (1.5 was tested — it clipped pixels to pure black/white) |
| 6 | Final resize | 224×224 | Match the network's input |

---

## 6. Step 3 — Augmentation & balancing

### Part A: Augmentation — getting more out of 2,563 images

Each time an image is used in training it gets randomly altered — flipped, rotated, brightened. The model never sees the exact same picture twice.

**Every transform was tested against one question:**

> *Could this change the correct grade of the image?*

If yes, it is either excluded or heavily restricted.

| Transform | Used? | Clinical reason |
|---|:---:|---|
| Horizontal flip | ✅ | Left and right eyes are mirror images anyway |
| Vertical flip | ✅ | Camera orientation varies between operators |
| Rotate ±25°, shift 8%, zoom ±10% | ✅ | Patient positioning differs between clinics |
| Brightness / contrast ±15% | ✅ | Lighting differs — kept small, CLAHE already stretched contrast |
| Hue / saturation (tiny) | ✅ | Camera colour balance varies — **kept tiny, colour is diagnostic** |
| Gaussian noise (mild) | ✅ | Simulates low-light camera grain |
| Small blackout patches | ✅ | Forces the model to use several regions, not one |
| **Elastic warping** | ❌ | **At lesion scale it doesn't bend a microaneurysm — it deletes it** |

![Individual augmentations](results/figures/augmentation_02_individual_techniques.png)
*Each transform shown in isolation on the same image.*

> 💡 That last row is worth noticing. Being able to explain **why something was left out** shows judgement, not just a copied recipe.

### Part B: Balancing the classes

With 1,805 healthy images and 193 severe ones, the model would barely notice the rare grades. Two standard fixes exist — and most tutorials apply **both**.

```mermaid
flowchart TD
    P["⚖️ Imbalance: 9.35 : 1"]
    P --> O1["Option A<br/><b>Weighted sampling</b><br/>show rare images more often"]
    P --> O2["Option B<br/><b>Weighted loss</b><br/>punish rare mistakes harder"]
    P --> O3["Option C<br/><b>Both together</b><br/>(what most tutorials do)"]
    O1 --> R1["QWK 0.8077 ✅<br/><i>chosen</i>"]
    O2 --> R2["QWK 0.8148<br/><i>equivalent</i>"]
    O3 --> R3["QWK 0.7842 ❌<br/><i>13.8 pts worse accuracy</i>"]
    style R1 fill:#d4edda,stroke:#155724,color:#000
    style R3 fill:#f8d7da,stroke:#721c24,color:#000
```

**Option C is mathematically redundant.** The sampler has *already* balanced each batch, so adding the same inverse-frequency weights in the loss applies the ~9.4× correction **twice**. It was measured, and it cost 13.8 percentage points of accuracy.

**Final choice: weighted sampling only**, with label smoothing of 0.05 in the loss. Label smoothing is appropriate here for a specific reason — human graders genuinely disagree on borderline cases, so a hard 0/1 target claims more certainty than the ground truth actually has.

![Sampling verification](results/figures/augmentation_05_sampling_verification.png)
*Before and after weighted sampling — each batch now contains roughly equal numbers of each grade.*

---

## 7. Step 4 — The model

### Choosing the architecture

Three candidates were loaded, their real parameter counts measured, and each scored on four weighted criteria.

```mermaid
flowchart LR
    subgraph CRIT ["Scoring criteria"]
        C1["ImageNet accuracy<br/><b>40%</b>"]
        C2["Compute efficiency<br/><b>25%</b>"]
        C3["Track record on DR<br/><b>20%</b>"]
        C4["Parameter count<br/><b>15%</b>"]
    end
    CRIT --> SCORE{"Weighted<br/>score"}
    SCORE --> A["ResNet-50<br/>23.5M params<br/><b>0.676</b>"]
    SCORE --> B["DenseNet-121<br/>7.0M params<br/><b>0.712</b>"]
    SCORE --> C["EfficientNet-B3<br/>10.7M params<br/><b>0.948</b> 🏆"]
    style C fill:#d4edda,stroke:#155724,color:#000
```

![Architecture comparison](results/figures/architecture_comparison.png)

EfficientNet-B3 won on the combination of the **highest ImageNet accuracy (81.6%)** and the **second-lowest parameter count**. ResNet-50 carries more than twice the parameters for lower accuracy.

### Transfer learning — the core idea

> EfficientNet-B3 has already learned to *see* — edges, textures, shapes — from 1.2 million everyday photographs. We reuse that and teach it one new thing: what retinopathy looks like.
>
> It's like hiring an experienced photographer and training them on eyes, rather than teaching a newborn from scratch.

### Model architecture

```mermaid
flowchart LR
    I["🖼️ Input<br/>224 × 224 × 3"]

    subgraph BACKBONE ["🧊 Backbone · pretrained, reused"]
        direction TB
        BB["<b>EfficientNet-B3</b><br/>pretrained on ImageNet<br/>10.7M parameters"]
    end

    F["Feature vector<br/>1,536 numbers"]

    subgraph HEAD ["🔥 Custom head · trained from scratch"]
        direction TB
        D1["Dropout 0.4"] --> L1["Linear 1536 → 512"] --> R["ReLU"]
        R --> BN["BatchNorm"] --> D2["Dropout 0.3"] --> L2["Linear 512 → 5"]
    end

    O["5 scores<br/>one per grade"]
    P["🎯 Prediction<br/>highest score wins"]

    I --> BACKBONE --> F --> HEAD --> O --> P

    style BB fill:#e3f2fd,stroke:#1565c0,color:#000
    style I fill:#f5f5f5,stroke:#616161,color:#000
    style P fill:#e8f5e9,stroke:#2e7d32,color:#000
```

**Total: 11,486,765 parameters**, of which 790,533 (6.9%) are the new head.

The two dropout layers are deliberate — one regularises at the feature boundary, the other inside the learned combination layer, with batch normalisation between them to keep activations well-scaled once the backbone starts updating.

### Two-phase training

Training everything at once would send wild gradients from the random new head backwards through the good pretrained features, wrecking them. So it happens in two phases:

```mermaid
flowchart LR
    subgraph P1 ["❄️ PHASE 1 · 10 epochs"]
        A1["Backbone<br/><b>FROZEN</b>"]
        A2["Head only trains<br/>790K params (6.9%)"]
        A3["Learning rate 1e-3"]
    end
    subgraph P2 ["🔥 PHASE 2 · 25 epochs"]
        B1["Backbone<br/><b>UNFROZEN</b>"]
        B2["Everything trains<br/>11.5M params (100%)"]
        B3["Backbone 1e-4 · Head 1e-3"]
    end
    P1 -->|"QWK 0.8077"| P2
    P2 -->|"QWK 0.8743"| R["✅ Best checkpoint<br/>epoch 16"]
    style P1 fill:#e3f2fd,stroke:#1565c0,color:#000
    style P2 fill:#fff3e0,stroke:#e65100,color:#000
    style R fill:#e8f5e9,stroke:#2e7d32,color:#000
```

![Training curves](results/figures/training_curves.png)
*Loss, balanced accuracy, validation QWK, and the learning-rate schedule across both phases. The vertical line marks the Phase 1 → Phase 2 transition.*

> 🔍 **A detail most implementations miss.** Setting `requires_grad = False` stops weights updating — but BatchNorm layers keep updating their internal statistics, so the backbone silently drifts. This project also sets those layers to eval mode, so "frozen" genuinely means frozen.

**Total training time: 12.8 minutes** on a free Kaggle T4 GPU.

---

## 8. Step 5 — Proving it works

It is easy to believe a design choice helped. This step **measures** whether it did.

### The ablation study

Remove one thing at a time and see what happens. Every run used the **same 10-epoch budget** so the comparison is fair.

| Configuration | Val QWK | Val accuracy | Δ QWK | Verdict |
|---|:---:|:---:|:---:|---|
| Baseline (sampler only) | 0.8077 | 72.86% | — | reference |
| Loss weights only | 0.8148 | 71.77% | +0.007 | no real difference |
| **Both corrections** | **0.7842** | **59.02%** | **−0.024** | ❌ **worse — choice confirmed** |
| No augmentation | 0.8177 | 74.68% | +0.010 | no real difference |
| **+ Phase 2 fine-tuning** | **0.8743** | **79.96%** | **+0.067** | ✅ **biggest single win** |

![Ablation study](results/figures/ablation_study.png)

> 🧪 **Two results went against expectation, and are reported anyway.** Augmentation did *not* help at the Phase 1 budget. An experiment that can only confirm what you already believe isn't an experiment.

### 🤔 An apparent contradiction — and why it isn't one

Two findings look like they disagree:

- The ablation says **augmentation didn't help**
- The overfitting check says the model **overfits badly** (gap of 31%)

```mermaid
flowchart TB
    Q["Augmentation didn't help,<br/>yet the model overfits.<br/>Contradiction?"]
    Q --> A["In <b>Phase 1</b>, only 790K of 11.5M<br/>parameters could change (6.9%)"]
    A --> B["A model that crippled<br/><b>cannot memorise</b> 2,563 images"]
    B --> C["So augmentation has nothing<br/>to restrain — it only costs capacity"]
    C --> D["Overfitting appeared in <b>Phase 2</b>,<br/>once all 11.5M params were free"]
    D --> E["✅ No contradiction.<br/>Augmentation is justified where it matters."]
    style Q fill:#fff3cd,stroke:#856404,color:#000
    style E fill:#d4edda,stroke:#155724,color:#000
```

The measured training accuracies confirm it directly: **76.35%** without augmentation versus **64.38%** with it. Augmentation *is* restraining the fit — it just wasn't needed at that budget.

![Overfitting analysis](results/figures/overfitting_analysis.png)

### Learning rate sensitivity

Three fine-tuning learning rates, identical 8-epoch budget:

| Backbone LR | Val QWK | Val accuracy | |
|:---:|:---:|:---:|---|
| **1e-4** | **0.8526** | **77.96%** | ✅ selected |
| 1e-5 | 0.8077 | 70.49% | under-trained at this budget |
| 1e-6 | 0.6590 | 61.20% | unable to adapt |

![LR sensitivity](results/figures/lr_sensitivity.png)

A spread of **0.19 QWK** — larger than the effect of any architectural decision in the project.

---

## 9. Step 6 — Final evaluation

The test set — 550 images untouched since Step 1 — is opened **once**.

### Why QWK and not just accuracy

```mermaid
flowchart TB
    subgraph ACC ["❌ Plain accuracy"]
        A1["Truth: grade 4<br/>Predicted: grade 3"] --> A2["Penalty: 1"]
        A3["Truth: grade 4<br/>Predicted: grade 0"] --> A4["Penalty: 1"]
        A5["<b>Treats both the same</b>"]
    end
    subgraph QWK ["✅ Quadratic Weighted Kappa"]
        B1["Truth: grade 4<br/>Predicted: grade 3"] --> B2["Penalty: 1² = 1"]
        B3["Truth: grade 4<br/>Predicted: grade 0"] --> B4["Penalty: 4² = 16"]
        B5["<b>Punishes distance</b>"]
    end
    style A5 fill:#f8d7da,stroke:#721c24,color:#000
    style B5 fill:#d4edda,stroke:#155724,color:#000
```

QWK penalises errors by **squared distance** between the predicted and true grade, and corrects for agreement that would happen by chance. Above 0.80 is conventionally "almost perfect agreement".

### The error pattern

![Error patterns](results/figures/error_patterns.png)

Of 550 images, **102 were wrong (18.5%)**. But:

```mermaid
pie showData
    title Where the 102 errors landed
    "Off by 1 grade (tolerable)" : 76
    "Off by 2 or more (serious)" : 24
```

**76% are adjacent-grade errors.** The most common confusions are Moderate↔Mild (34 cases) and Severe↔Proliferative (11 cases) — exactly the boundaries where human graders also disagree, because the ICDR grades are defined by lesion counts on a continuum.

### Seeing inside the model — Grad-CAM

Grad-CAM produces a heatmap of which parts of the image drove each prediction.

![Grad-CAM on correct predictions](results/figures/gradcam_correct.png)

| Grade predicted | Where the model looks |
|---|---|
| **No DR** | Overall retinal structure — optic disc and blood vessels |
| **Mild / Moderate** | Small focal spots, where microaneurysms and exudates sit |
| **Severe / Proliferative** | Spread widely across the retina — diffuse damage |

> 🩺 **Why this matters clinically.** A doctor asked to accept or override an automated grade needs to see *why* it was given. If the heatmap sits on the image border instead of the retina, that's a signal to ignore the prediction.

### Test-time augmentation — tried and rejected

| Mode | Accuracy | QWK |
|---|:---:|:---:|
| **Standard, single pass** ✅ | **81.45%** | **0.8909** |
| 4-flip averaging | 81.27% | 0.8885 |

It didn't help — a difference of one image. The explanation is straightforward: training already included flips, so the model was *already* flip-invariant. Averaging over flips adds no new information. Reported as a measured negative result.

---

## 10. Step 7 — Refinement

Three improvements applied to the trained model **without retraining it**.

### 10.1 How much should you trust each number?

Every metric was **bootstrapped**: the 550 test predictions were resampled 2,000 times and each metric recomputed, producing a range rather than a point.

The result is uncomfortable but honest:

| Grade | Recall | 95% interval | Width | Test images |
|---|:---:|:---:|:---:|:---:|
| No DR | 0.974 | 0.948 – 0.990 | **0.042** | 271 |
| Severe | 0.448 | 0.265 – 0.643 | **0.379** | 29 |

The Severe interval is **nine times wider**. Saying "Severe recall is 44.8%" claims a precision the data cannot support. The honest statement is *"44.8%, somewhere between 27% and 64%, based on 29 images"* — and the fix is more data, not a better model.

### 10.2 Making the confidence numbers mean something

The app shows a confidence percentage and uses it to flag cases for human review. That is only safe if the number is truthful — among predictions made at 80% confidence, roughly 80% *should* be correct.

**Temperature scaling** fits a single number on the validation set and divides the model's raw scores by it. It cannot change which grade wins, so accuracy and QWK are untouched — only the confidence values move.

| | Before | After |
|---|:---:|:---:|
| Calibration error (ECE) | 0.0410 | **0.0316** ✅ |
| Mean confidence | 0.831 | 0.797 |
| Accuracy | 0.8145 | 0.8145 *(unchanged by design)* |

![Calibration reliability](results/figures/calibration_reliability.png)
*Perfect calibration is the dotted diagonal. Bars below the line mean over-confidence.*

Fitted temperature **T = 1.1479** — above 1, meaning the model was over-confident and needed softening.

### 10.3 Turning that into a safety mechanism

With truthful confidences, a referral threshold becomes a measurable workflow decision:

| Send to a human if confidence below… | Images flagged | Errors caught |
|:---:|:---:|:---:|
| 50% | 51 (9.3%) | 24 of 102 |
| **60%** | **95 (17.3%)** | **45 of 102** |
| 70% | 144 (26.2%) | 59 of 102 |

> 🎯 **At the 60% threshold, reviewing roughly one image in six catches 44% of all the model's mistakes.** That converts a known weakness into a managed process.

---

## 11. Two stories worth reading

### 🐛 Story 1 — A silent bug that destroyed the training data

This is the single most important thing that happened in this project.

**What was written:**

```python
A.GaussNoise(var_limit=(5, 25), p=0.3)   # intended: gentle noise
```

That argument name was correct for Albumentations **1.x**. The installed version was **2.x**, which renamed it. And here is the trap:

> **Albumentations 2.x does not raise an error for an unknown argument. It prints a warning and silently uses its own default instead.**

```mermaid
flowchart TD
    A["Code says:<br/><code>var_limit=(5, 25)</code><br/>≈ 3 grey levels of noise"]
    A --> B{"Library version?"}
    B -->|"1.x"| C["✅ Works as written"]
    B -->|"2.x (installed)"| D["⚠️ Argument silently dropped"]
    D --> E["Default used instead:<br/><code>std_range=(0.2, 0.44)</code><br/><b>≈ 52 grey levels</b>"]
    E --> F["💥 ~20× too much noise<br/>on 30% of training images"]
    style C fill:#d4edda,stroke:#155724,color:#000
    style F fill:#f8d7da,stroke:#721c24,color:#000
```

**Why it stayed hidden:** an earlier line said `warnings.filterwarnings('ignore')`. The library *was* warning. Python had been told to hide it.

**How it was found — not by reading the code, but by a measurement:**

| | Peak training accuracy |
|---|:---:|
| Model **with** augmentation | 64.38% |
| Same model **without** augmentation | **76.35%** |

A model that cannot fit its own training data is not over-regularised — it is being fed corrupted inputs. That gap was the clue.

**The impact of fixing it:**

| Metric | Before | After |
|---|:---:|:---:|
| Test accuracy | 58.55% | **81.45%** |
| QWK | 0.7708 | **0.8909** |
| Moderate DR recall | **4.7%** | **73.3%** |

Moderate DR went from 7 correct out of 150, to 110 out of 150.

**The lasting fix was procedural, not a one-line patch:**

1. 📌 **Pin library versions** — `albumentations==2.0.8`, `timm==1.0.29`
2. 👀 **Stop hiding warnings** — keep `UserWarning` visible (that's the category Albumentations uses)
3. ✅ **Verify what actually ran** — print the parameters the library is *really* using, so documented settings can be compared against executed ones

That third measure is the durable one. It turns a silent failure into a visible one.

---

### ⚖️ Story 2 — A metric improvement that was rejected

Near the end, a well-known technique was tried: instead of taking the highest-scoring grade, compute an **expected grade** from the probabilities and convert it back using four fitted cut-points. Several winning Kaggle solutions used this.

**It worked — on the headline metric.**

| Decision rule | Accuracy | QWK | Macro F1 |
|---|:---:|:---:|:---:|
| Standard (argmax) | **81.45%** | 0.8909 | **0.6685** |
| Fitted cut-points | 76.91% | **0.9094** ⬆️ | 0.5656 |

QWK went **up**. Everything else went **down**. Then the per-grade breakdown showed where:

| Grade | Recall before | Recall after | Change |
|---|:---:|:---:|:---:|
| No DR | 0.974 | 0.971 | −0.004 |
| Mild | 0.643 | 0.446 | −0.196 |
| Moderate | 0.733 | 0.707 | −0.027 |
| Severe | 0.448 | 0.793 | +0.345 |
| **Proliferative DR** | **0.568** | **0.136** | **−0.432** 🚨 |

**Correctly identified proliferative disease fell from 25 of 44 patients to 6 of 44.** Thirty-eight people with the most sight-threatening grade would have been missed.

**Why it happened — the mechanism is structural, not accidental:**

```mermaid
flowchart TD
    A["QWK penalises errors by<br/><b>squared</b> grade distance"]
    A --> B["Calling a grade-4 patient 'Severe'<br/>costs (4−3)² = <b>1</b>"]
    A --> C["Calling a grade-2 patient 'PDR'<br/>costs (4−2)² = <b>4</b>"]
    B --> D["So predicting grade 4 is<br/><b>expensive</b> — the optimiser avoids it"]
    C --> D
    D --> E["Fitted upper cut-point: <b>3.836</b><br/>almost nothing reaches it"]
    E --> F["📈 QWK improves<br/>📉 the model gets clinically worse"]
    style F fill:#f8d7da,stroke:#721c24,color:#000
```

**It also wasn't statistically real.** A paired bootstrap gave a QWK difference of +0.019 with a 95% interval of **[−0.002, +0.043]** — which spans zero.

**The decision rule applied:** adopt only if *all four* hold —

| | Criterion | Result |
|:---:|---|:---:|
| 1 | Validation QWK improves | ✅ |
| 2 | Accuracy drops ≤ 1 point | ❌ fell 4.55 |
| 3 | Macro F1 drops ≤ 0.02 | ❌ fell 0.103 |
| 4 | Bootstrap interval excludes zero | ❌ spans zero |

**Three of four failed. The technique was rejected.**

> 💡 **The general lesson:** an aggregate metric can be improved by a change that makes the system worse. Metric optimisation must be checked against per-class consequence before adoption — and for a screening tool, the consequence that dominates is recall on sight-threatening disease.

![Ordinal thresholds](results/figures/ordinal_thresholds.png)

---

## 12. Repository structure

```
.
├── README.md                    ← you are here
├── LICENSE                      MIT (code only — dataset and model excluded)
├── requirements.txt             training / notebook environment
├── .gitignore                   excludes secrets and the 9 GB dataset
├── .gitattributes               Git LFS rules for large binaries
│
├── notebooks/
│   ├── 01_dr_pipeline_steps1-6.ipynb        ★ main pipeline (clean, Kaggle)
│   ├── colab/
│   │   └── 01_dr_pipeline_steps1-6_colab.ipynb   same, Google Colab paths
│   ├── executed/                            ← with all outputs (evidence)
│   │   ├── 01_dr_pipeline_steps1-6_EXECUTED.ipynb
│   │   └── 02_posthoc_analysis_EXECUTED.ipynb
│   └── archive/
│       └── initial_draft_2026-09-27.ipynb   early draft, kept for history
│
├── app/                         ← the deployed web application
│   ├── app.py                   Gradio interface + Grad-CAM
│   ├── requirements.txt         Hugging Face Spaces dependencies
│   └── README.md                Space card + deployment steps
│
├── models/
│   ├── best_dr_model.pth        trained weights (44 MB, Git LFS)
│   └── README.md                how to load it
│
├── results/
│   ├── figures/                 37 generated figures
│   └── metrics/
│       ├── final_results.csv    every metric with its confidence interval
│       └── experiments.csv      ablation and learning-rate results
│
└── docs/
    └── project_guide.md         step-by-step build guide
```

| Want to… | Open this |
|---|---|
| **Read the code** | `notebooks/01_dr_pipeline_steps1-6.ipynb` |
| **See the results without running anything** | `notebooks/executed/` |
| **Run the web app** | `app/` |
| **Get the numbers as data** | `results/metrics/` |
| **See every figure** | `results/figures/` |

---

## 13. Reproducing this work

### Option A — Kaggle (recommended, free GPU)

```mermaid
flowchart LR
    A["1️⃣ Import<br/>notebooks/01_...ipynb"] --> B["2️⃣ Settings:<br/>GPU T4 · Internet ON"]
    B --> C["3️⃣ Add Input →<br/>APTOS 2019 competition"]
    C --> D["4️⃣ Restart session<br/><i>(so the mount is picked up)</i>"]
    D --> E["5️⃣ Run All<br/>≈ 80 minutes"]
    style E fill:#e8f5e9,stroke:#2e7d32,color:#000
```

1. Accept the [competition rules](https://www.kaggle.com/competitions/aptos2019-blindness-detection/rules) — required before the data is available
2. Kaggle → **Create → New Notebook → File → Import Notebook**
3. Settings panel: **Accelerator = GPU T4**, **Internet = On**
4. **+ Add Input → Competitions →** search `aptos` → add
5. ⚠️ **Restart the session** — inputs attached to a running kernel aren't mounted until it restarts
6. **Run All**

### Option B — Google Colab

Use `notebooks/colab/01_dr_pipeline_steps1-6_colab.ipynb`. You will need a Kaggle API token to download the dataset (see Step 1.4 inside the notebook).

### ✅ Four numbers that tell you it worked

| Cell | Look for | Expected |
|---|---|---|
| 3.3.1 | `std_range` | `(0.01, 0.04)` — **not** `(0.2, 0.44)` |
| 3.1.1 | Device | `cuda` |
| 6.4.1 | Moderate recall | above ~0.70 |
| 6.5.1 | Accuracy / QWK | ~81% / ~0.89 |

### Option C — Just run the app locally

```bash
pip install -r app/requirements.txt gradio
cp models/best_dr_model.pth app/
cd app && python app.py
```

Opens at `http://localhost:7860`.

---

## 14. Limitations

> This system is a **triage aid**, not a diagnostic device. Being clear about what it cannot do is part of the work.

| # | Limitation | Consequence |
|---|---|---|
| 1 | **Single-source training data** — one screening programme in India | Performance on other populations, skin/retinal pigmentations and camera models is **unverified**. This is the most serious limitation and nothing here addresses it. |
| 2 | **Tiny rare-class test support** — 29 Severe, 44 PDR images | One image moves Severe recall by 3.4 points. Those numbers are indicative, not precise. |
| 3 | **Single training run**, one random seed | Small differences between experiments could be run-to-run variance. |
| 4 | **No external validation** on Messidor-2 or IDRiD | No claim of generalisation beyond APTOS is supportable. |
| 5 | **Resolution ceiling** — trained at 224×224 | Microaneurysms occupy 1–3 pixels at that scale. The small-lesion grades are exactly where performance is weakest. |
| 6 | **Imperfect ground truth** | Human graders disagree on borderline cases, placing an unknown ceiling on achievable agreement. |
| 7 | **Classification, not ordinal regression** | The grade ordering is used at evaluation time but not during training. |

### What the system does well, and what it doesn't

| ✅ Strong | ⚠️ Weak |
|---|---|
| Clears healthy retinas reliably — **0.974 recall at 0.971 precision** on No DR, which is ~half of all screening volume | Recall on the referral grades (0.45 and 0.57) is **insufficient for autonomous use** |
| Fails gracefully — 76% of errors are one grade off | Rare-grade results carry very wide uncertainty |
| Confidence is meaningful after calibration — reviewing 17% of images catches 44% of errors | Never tested on data from outside the training population |

### Future work, in priority order

1. **External validation** on Messidor-2 or IDRiD — nothing else can substitute for this
2. **Increase input resolution** to 300×300 (EfficientNet-B3's native size) — targets the weakest grades directly
3. **Ordinal regression head** — learn the grade ordering during training, where the loss can respect clinical cost, instead of imposing it afterwards (see [Story 2](#-story-2--a-metric-improvement-that-was-rejected))
4. **Architectural ensemble** with a structurally different backbone
5. **Multiple seeds**, reporting mean and standard deviation
6. **Cost-sensitive training** weighted towards recall on grades 3 and 4
7. **Prospective clinical evaluation** against a reading centre

---

## 📚 References

1. Asia Pacific Tele-Ophthalmology Society. (2019). *APTOS 2019 blindness detection* [Data set]. Kaggle. https://www.kaggle.com/competitions/aptos2019-blindness-detection
2. Buslaev, A., et al. (2020). Albumentations: Fast and flexible image augmentations. *Information, 11*(2), 125. https://doi.org/10.3390/info11020125
3. Cohen, J. (1968). Weighted kappa. *Psychological Bulletin, 70*(4), 213–220. https://doi.org/10.1037/h0026256
4. Guo, C., et al. (2017). On calibration of modern neural networks. *ICML*. https://proceedings.mlr.press/v70/guo17a.html
5. Loshchilov, I., & Hutter, F. (2019). Decoupled weight decay regularization. *ICLR*. https://openreview.net/forum?id=Bkg6RiCqY7
6. Selvaraju, R. R., et al. (2017). Grad-CAM. *ICCV*, 618–626. https://doi.org/10.1109/ICCV.2017.74
7. Tan, M., & Le, Q. V. (2019). EfficientNet. *ICML*. https://proceedings.mlr.press/v97/tan19a.html
8. Wilkinson, C. P., et al. (2003). Proposed international clinical diabetic retinopathy and diabetic macular edema disease severity scales. *Ophthalmology, 110*(9), 1677–1682. https://doi.org/10.1016/S0161-6420(03)00475-5
9. Zuiderveld, K. (1994). Contrast limited adaptive histogram equalization. *Graphics Gems IV*, 474–485. https://doi.org/10.1016/B978-0-12-336156-1.50061-6

---

## 📄 License & attribution

Code released under the [MIT License](LICENSE).

The **APTOS 2019 dataset is not included** in this repository and is governed by Kaggle's competition rules. The **trained weights** are for academic use only.

**Built with:** PyTorch · timm · Albumentations · OpenCV · scikit-learn · Gradio

---

<div align="center">

### ⚠️ Medical disclaimer

**This is a university coursework prototype, not a medical device.**

It has no regulatory approval and must not be used to diagnose, treat, or make
any decision about the care of a real patient. Training data came predominantly
from a single population; performance elsewhere is unverified.

**If you have concerns about your eyes, see a qualified ophthalmologist.**

</div>
