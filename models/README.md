# Trained model

`best_dr_model.pth` — EfficientNet-B3 fine-tuned on APTOS 2019 (44 MB).

## Contents of the checkpoint

```python
{
  'model_state_dict': ...,       # trained weights
  'architecture':     'efficientnet_b3',
  'num_classes':      5,
  'img_size':         224,
  'class_labels':     {0: 'No DR', ..., 4: 'Proliferative DR'},
  'imagenet_mean':    [0.485, 0.456, 0.406],
  'imagenet_std':     [0.229, 0.224, 0.225],
  'history_phase1':   {...},     # per-epoch metrics, frozen backbone
  'history_phase2':   {...},     # per-epoch metrics, fine-tuning
}
```

## Loading it

```python
import torch, timm, torch.nn as nn

class DRModel(nn.Module):
    def __init__(self, num_classes=5, pretrained=False):
        super().__init__()
        self.backbone = timm.create_model('efficientnet_b3',
                                          pretrained=pretrained, num_classes=0)
        self.classifier = nn.Sequential(
            nn.Dropout(0.4),
            nn.Linear(self.backbone.num_features, 512),
            nn.ReLU(inplace=True),
            nn.BatchNorm1d(512),
            nn.Dropout(0.3),
            nn.Linear(512, num_classes),
        )
    def forward(self, x):
        return self.classifier(self.backbone(x))

model = DRModel().to('cpu')
# weights_only=False: the checkpoint stores the training history alongside the
# weights, and PyTorch 2.6+ defaults to a safe-mode unpickler that refuses it.
ckpt = torch.load('best_dr_model.pth', map_location='cpu', weights_only=False)
model.load_state_dict(ckpt['model_state_dict'])
model.eval()
```

## Important

Inference **must** use the same preprocessing as training (see `app/app.py`).
A mismatch between training-time and inference-time preprocessing is the most
common reason a deployed model behaves differently from its notebook.

Calibration temperature **T = 1.1479**. Divide the logits by T before the
softmax to obtain calibrated confidences.

**Not a medical device.** Coursework prototype, no regulatory approval.
