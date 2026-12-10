"""
Diabetic Retinopathy Stage Detection - Gradio web application
=============================================================
Deployment target: Hugging Face Spaces (CPU basic tier is sufficient).

Files this Space needs:
    app.py             this file
    requirements.txt   pinned dependencies
    best_dr_model.pth  the checkpoint saved by Step 4.7.1 (~44 MB)

CRITICAL: the preprocessing below is a byte-for-byte copy of
preprocess_image() from Step 2 of the notebook. A mismatch between
training-time and inference-time preprocessing is the single most
common reason a deployed medical model behaves differently from its
notebook. Any change made in the notebook must be mirrored here.
"""

import os

import cv2
import gradio as gr
import numpy as np
import timm
import torch
import torch.nn as nn

# ==============================================================
# 1. Configuration
# ==============================================================
MODEL_PATH = "best_dr_model.pth"
IMG_SIZE = 224
WORK_SIZE = IMG_SIZE * 2          # enhancement resolution (see Step 2.9.1)
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

CLASS_LABELS = {
    0: "No DR",
    1: "Mild NPDR",
    2: "Moderate NPDR",
    3: "Severe NPDR",
    4: "Proliferative DR",
}

# Referral guidance follows the usual screening-pathway intervals.
# This is decision SUPPORT text, not a clinical instruction.
REFERRAL_GUIDANCE = {
    0: "Routine re-screening in 12 months.",
    1: "Routine re-screening in 12 months; document baseline findings.",
    2: "Re-screening in 6 months; consider ophthalmology review.",
    3: "Refer to ophthalmology - sight-threatening disease likely.",
    4: "Urgent ophthalmology referral - risk of vision loss.",
}

device = torch.device("cpu")


# ==============================================================
# 2. Model definition (must match the notebook's DRModel exactly)
# ==============================================================
class DRModel(nn.Module):
    """EfficientNet-B3 backbone with the custom 5-class DR head."""

    def __init__(self, num_classes=5, pretrained=False):
        super().__init__()
        # pretrained=False: the trained weights come from the checkpoint,
        # so the Space does not need to download ImageNet weights at boot.
        self.backbone = timm.create_model(
            "efficientnet_b3", pretrained=pretrained, num_classes=0
        )
        num_features = self.backbone.num_features  # 1536 for B3
        self.classifier = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(num_features, 512),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(512),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes),
        )

    def forward(self, x):
        return self.classifier(self.backbone(x))


def load_model():
    """Load the trained checkpoint once, at Space startup."""
    if not os.path.exists(MODEL_PATH):
        raise FileNotFoundError(
            f"{MODEL_PATH} not found. Upload the checkpoint saved by "
            f"Step 4.7.1 of the notebook into this Space."
        )
    model = DRModel(num_classes=5, pretrained=False).to(device)
        # weights_only=False: PyTorch 2.6 made safe mode the default, and this
    # checkpoint was written by our own training notebook.
    checkpoint = torch.load(MODEL_PATH, map_location=device,
                            weights_only=False)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    return model


model = load_model()


# ==============================================================
# 3. Preprocessing - identical to the notebook's Step 2 pipeline
# ==============================================================
def crop_black_borders(image, tolerance=10):
    """Crop the black background surrounding the circular retinal region."""
    gray = cv2.cvtColor(image, cv2.COLOR_RGB2GRAY)
    _, mask = cv2.threshold(gray, tolerance, 255, cv2.THRESH_BINARY)
    contours, _ = cv2.findContours(
        mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE
    )
    if len(contours) == 0:
        return image
    x, y, w, h = cv2.boundingRect(max(contours, key=cv2.contourArea))
    margin = int(min(w, h) * 0.02)
    x1, y1 = max(0, x - margin), max(0, y - margin)
    x2 = min(image.shape[1], x + w + margin)
    y2 = min(image.shape[0], y + h + margin)
    return image[y1:y2, x1:x2]


def apply_clahe(image, clip_limit=2.0, tile_grid_size=(8, 8)):
    """CLAHE on the L channel only, so diagnostic colour is preserved."""
    lab = cv2.cvtColor(image, cv2.COLOR_RGB2LAB)
    l_channel, a_channel, b_channel = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    merged = cv2.merge([clahe.apply(l_channel), a_channel, b_channel])
    return cv2.cvtColor(merged, cv2.COLOR_LAB2RGB)


def enhance_edges(image, blur_kernel=9, weight=0.6):
    """Gentle unsharp mask: original + weight * (original - blurred)."""
    blurred = cv2.GaussianBlur(image, (blur_kernel, blur_kernel), 0)
    return cv2.addWeighted(image, 1.0 + weight, blurred, -weight, 0)


def preprocess(image_rgb):
    """Full pipeline: crop -> work-size -> CLAHE -> denoise -> sharpen -> resize."""
    img = crop_black_borders(image_rgb)
    img = cv2.resize(img, (WORK_SIZE, WORK_SIZE), interpolation=cv2.INTER_LINEAR)
    img = apply_clahe(img)
    img = cv2.GaussianBlur(img, (3, 3), 0)
    img = enhance_edges(img)
    img = cv2.resize(img, (IMG_SIZE, IMG_SIZE), interpolation=cv2.INTER_LINEAR)
    return img


def to_tensor(img_uint8):
    """ImageNet-normalised CHW float tensor with a batch dimension."""
    arr = img_uint8.astype(np.float32) / 255.0
    arr = (arr - IMAGENET_MEAN) / IMAGENET_STD
    return torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0).to(device)


# ==============================================================
# 4. Grad-CAM - implemented directly so the Space needs no extra library
# ==============================================================
def grad_cam(model, input_tensor, target_class, display_img):
    """
    Produce a Grad-CAM heatmap overlay for one image.

    Hooks the final MBConv block, weights its channels by the gradient
    of the target logit, and overlays the result on the input image.
    """
    activations, gradients = {}, {}
    target_layer = model.backbone.blocks[-1]

    def fwd_hook(_, __, output):
        activations["value"] = output.detach()

    def bwd_hook(_, __, grad_output):
        gradients["value"] = grad_output[0].detach()

    h1 = target_layer.register_forward_hook(fwd_hook)
    h2 = target_layer.register_full_backward_hook(bwd_hook)

    try:
        model.zero_grad()
        output = model(input_tensor)
        output[0, target_class].backward()

        acts = activations["value"][0]                  # (C, H, W)
        grads = gradients["value"][0]                   # (C, H, W)
        weights = grads.mean(dim=(1, 2), keepdim=True)  # channel importance
        cam = torch.relu((weights * acts).sum(dim=0)).cpu().numpy()
    finally:
        h1.remove()
        h2.remove()

    # Normalise to 0-1 and resize to the display image
    if cam.max() > cam.min():
        cam = (cam - cam.min()) / (cam.max() - cam.min())
    cam = cv2.resize(cam, (display_img.shape[1], display_img.shape[0]))

    heatmap = cv2.applyColorMap(np.uint8(255 * cam), cv2.COLORMAP_JET)
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)
    return np.uint8(0.55 * display_img + 0.45 * heatmap)


# ==============================================================
# 5. Inference callback
# ==============================================================
def analyse(image, use_tta):
    """
    Run the full inference path for one uploaded fundus image.

    Returns:
        (preprocessed image, Grad-CAM overlay, class->probability dict,
         markdown summary)
    """
    if image is None:
        return None, None, {}, "Upload a retinal fundus image to begin."

    processed = preprocess(image)
    input_tensor = to_tensor(processed)

    with torch.no_grad():
        if use_tta:
            # Retinal images have no canonical orientation, so averaging
            # over flips is label-preserving and reduces variance.
            variants = [
                input_tensor,
                torch.flip(input_tensor, dims=[3]),
                torch.flip(input_tensor, dims=[2]),
                torch.flip(input_tensor, dims=[2, 3]),
            ]
            probs = torch.stack(
                [torch.softmax(model(v), dim=1) for v in variants]
            ).mean(dim=0)[0]
        else:
            probs = torch.softmax(model(input_tensor), dim=1)[0]

    probs = probs.cpu().numpy()
    pred = int(probs.argmax())
    confidence = float(probs[pred])

    overlay = grad_cam(model, to_tensor(processed), pred, processed)

    confidences = {CLASS_LABELS[i]: float(probs[i]) for i in range(5)}

    # Low-confidence cases are flagged for human review rather than
    # being reported with the same weight as confident ones.
    flag = ""
    if confidence < 0.50:
        flag = (
            "\n\n**Low confidence.** This case should be reviewed by a "
            "human grader before any decision is made."
        )

    summary = (
        f"### Predicted stage: {CLASS_LABELS[pred]}\n"
        f"**Confidence:** {confidence * 100:.1f}%\n\n"
        f"**Suggested pathway:** {REFERRAL_GUIDANCE[pred]}\n\n"
        f"The heatmap shows the retinal regions that most influenced this "
        f"prediction. Attention on lesions, vessels or the optic disc is "
        f"expected; attention on image borders or artifacts indicates the "
        f"prediction should not be trusted.{flag}"
    )

    return processed, overlay, confidences, summary


# ==============================================================
# 6. Interface
# ==============================================================
DISCLAIMER = """
> **Not a medical device.** This is a university coursework prototype trained
> on the APTOS 2019 dataset. It is a screening aid for demonstration only,
> has no regulatory approval, and must not be used to diagnose, treat or make
> any decision about a real patient. Training data came predominantly from
> Indian clinics, so performance on other populations is unverified.
"""

with gr.Blocks(title="Diabetic Retinopathy Stage Detection",
               theme=gr.themes.Soft(primary_hue="teal")) as demo:

    gr.Markdown("# Diabetic Retinopathy Stage Detection")
    gr.Markdown(
        "EfficientNet-B3 with transfer learning, grading retinal fundus "
        "images on the 5-point ICDR scale (0 = No DR to 4 = Proliferative DR)."
    )
    gr.Markdown(DISCLAIMER)

    with gr.Row():
        with gr.Column(scale=1):
            image_input = gr.Image(type="numpy", label="Retinal fundus image")
            tta_toggle = gr.Checkbox(
                value=True,
                label="Test-time augmentation",
                info="Averages over 4 flips. Slower, slightly more stable.",
            )
            analyse_btn = gr.Button("Analyse", variant="primary")

        with gr.Column(scale=1):
            summary_output = gr.Markdown()
            label_output = gr.Label(num_top_classes=5,
                                    label="Stage probabilities")

    with gr.Row():
        processed_output = gr.Image(label="After preprocessing")
        gradcam_output = gr.Image(label="Grad-CAM: where the model looked")

    analyse_btn.click(
        fn=analyse,
        inputs=[image_input, tta_toggle],
        outputs=[processed_output, gradcam_output, label_output, summary_output],
    )

    gr.Markdown(
        "**Pipeline:** border crop -> CLAHE contrast enhancement -> "
        "denoising -> edge enhancement -> 224x224 -> EfficientNet-B3 -> "
        "5-class softmax. Preprocessing is identical to training."
    )

if __name__ == "__main__":
    demo.launch()
