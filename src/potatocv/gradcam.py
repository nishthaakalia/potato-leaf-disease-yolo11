"""Grad-CAM for an Ultralytics YOLO classification model (hooks the last feature block before the Classify head)."""
import numpy as np
import torch
from PIL import Image


class YoloClsGradCAM:
    def __init__(self, det_model, imgsz=224):
        self.net = det_model.float().eval()
        layers = self.net.model
        self.target = layers[-2]  # last backbone block (C2PSA) feeding the Classify head
        self.imgsz = imgsz
        self.act = self.grad = None
        self.target.register_forward_hook(lambda m, i, o: setattr(self, "act", o))
        self.target.register_full_backward_hook(lambda m, gi, go: setattr(self, "grad", go[0]))

    def __call__(self, img: Image.Image, cls: int) -> np.ndarray:
        x = torch.from_numpy(np.asarray(img.resize((self.imgsz, self.imgsz)), dtype=np.float32) / 255.0).permute(2, 0, 1)[None]
        x.requires_grad_(True)
        for p in self.net.parameters():
            p.requires_grad_(True)
        out = self.net(x)
        out = out[0] if isinstance(out, (list, tuple)) else out
        self.net.zero_grad()
        out[0, cls].backward()
        w = self.grad.mean(dim=(2, 3), keepdim=True)
        cam = torch.relu((w * self.act).sum(1))[0].detach().numpy()
        cam = cam / (cam.max() + 1e-8)
        return np.asarray(Image.fromarray(np.uint8(255 * cam)).resize((self.imgsz, self.imgsz), Image.Resampling.BILINEAR)) / 255.0
