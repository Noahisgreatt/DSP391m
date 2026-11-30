"""OSNet x1.0, a person re-identification (ReID) network (Zhou et al., ICCV 2019), our own PyTorch code.

ReID answers "is this the same person?". Each person crop becomes 512 numbers (an appearance
vector); crops of the same person give vectors that point the same way, so their cosine
similarity is close to 1, and different people give lower values. The tracker uses it to keep a
person's ID through occlusions (src/behavior.py, IoUTracker); the multi-camera step will use it to
match people across cameras.

OSNet's idea ("omni-scale"): every block looks at the crop through 4 streams with 1, 2, 3 and 4
stacked 3x3 convolutions (small to large receptive field, i.e. details like a logo up to the whole
body shape), and a small gate network decides how much of each stream to keep.

Layer names follow torchreid's checkpoints, so its pretrained weights load directly.
tests/test_reid.py checks the output equals torchreid's own osnet.py (fetched by
third_party/fetch.py, never used by the project) with the same weights.
Weights: osnet_x1_0 trained on all of MSMT17 (torchreid model zoo, "MSMT17, combineall"):
    python -m src.models.reid download
This file is separate from nets.py on purpose: DVC's training / evaluation stages depend on
nets.py, so adding ReID there would make DVC want to re-run them.
"""
from __future__ import annotations

import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.models import nets

WEIGHTS = "osnet_x1_0_msmt17"
nets.WEIGHT_SOURCES[WEIGHTS] = (     # registered here (not in nets.py, see above); a 17 MB file
    "osnet_x1_0_msmt17_combineall.pth",
    "https://drive.google.com/uc?export=download&id=1IosIFlLiulGIjwW3H8uMRmx3MzPwf86x")
CROP_W, CROP_H = 128, 256           # the crop size OSNet was trained with (width, height)
MEAN, STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)   # ImageNet RGB statistics


class ConvBN(nn.Module):
    """Convolution + batch norm (+ ReLU). torchreid's ConvLayer / Conv1x1 / Conv1x1Linear."""

    def __init__(self, cin, cout, k=1, stride=1, relu=True):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, k, stride, k // 2, bias=False)
        self.bn = nn.BatchNorm2d(cout)
        self.use_relu = relu

    def forward(self, x):
        x = self.bn(self.conv(x))
        return F.relu(x) if self.use_relu else x


class LightConv(nn.Module):
    """Cheap 3x3 convolution: 1x1 convolution, then a depthwise 3x3 (one filter per channel)."""

    def __init__(self, c):
        super().__init__()
        self.conv1 = nn.Conv2d(c, c, 1, bias=False)
        self.conv2 = nn.Conv2d(c, c, 3, padding=1, groups=c, bias=False)
        self.bn = nn.BatchNorm2d(c)

    def forward(self, x):
        return F.relu(self.bn(self.conv2(self.conv1(x))))


class Gate(nn.Module):
    """Per-channel weights 0..1 computed from the stream itself (shared by the 4 streams)."""

    def __init__(self, c, reduction=16):
        super().__init__()
        self.fc1 = nn.Conv2d(c, c // reduction, 1)
        self.fc2 = nn.Conv2d(c // reduction, c, 1)

    def forward(self, x):
        return x * torch.sigmoid(self.fc2(F.relu(self.fc1(F.adaptive_avg_pool2d(x, 1)))))


class OSBlock(nn.Module):
    """Omni-scale block: 4 streams of 1..4 LightConvs, gated and summed, plus a shortcut."""

    def __init__(self, cin, cout):
        super().__init__()
        mid = cout // 4
        self.conv1 = ConvBN(cin, mid)
        self.conv2a = LightConv(mid)
        self.conv2b = nn.Sequential(*[LightConv(mid) for _ in range(2)])
        self.conv2c = nn.Sequential(*[LightConv(mid) for _ in range(3)])
        self.conv2d = nn.Sequential(*[LightConv(mid) for _ in range(4)])
        self.gate = Gate(mid)
        self.conv3 = ConvBN(mid, cout, relu=False)
        self.downsample = ConvBN(cin, cout, relu=False) if cin != cout else None

    def forward(self, x):
        x1 = self.conv1(x)
        x2 = sum(self.gate(s(x1)) for s in (self.conv2a, self.conv2b, self.conv2c, self.conv2d))
        shortcut = x if self.downsample is None else self.downsample(x)
        return F.relu(self.conv3(x2) + shortcut)


class OSNet(nn.Module):
    """(n, 3, 256, 128) normalised RGB crops -> (n, 512) appearance vectors (not yet L2-normalised).
    width 1.0 = OSNet x1.0 (2.2M parameters); 0.25 = x0.25. The identity classifier used in
    training is not needed for ReID, so it is left out."""

    def __init__(self, width=1.0, layers=(2, 2, 2), feature_dim=512):
        super().__init__()
        c = [round(v * width) for v in (64, 256, 384, 512)]
        self.conv1 = ConvBN(3, c[0], 7, stride=2)
        self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)
        self.conv2 = self._stage(c[0], c[1], layers[0], shrink=True)
        self.conv3 = self._stage(c[1], c[2], layers[1], shrink=True)
        self.conv4 = self._stage(c[2], c[3], layers[2], shrink=False)
        self.conv5 = ConvBN(c[3], c[3])
        self.fc = nn.Sequential(nn.Linear(c[3], feature_dim), nn.BatchNorm1d(feature_dim), nn.ReLU(inplace=True))

    @staticmethod
    def _stage(cin, cout, n, shrink):
        blocks = [OSBlock(cin, cout)] + [OSBlock(cout, cout) for _ in range(n - 1)]
        if shrink:                                   # halve height and width
            blocks.append(nn.Sequential(ConvBN(cout, cout), nn.AvgPool2d(2, stride=2)))
        return nn.Sequential(*blocks)

    def forward(self, x):
        x = self.conv5(self.conv4(self.conv3(self.conv2(self.maxpool(self.conv1(x))))))
        return self.fc(x.mean((2, 3)))

    def load_pretrained(self, path=None):
        path = path or nets.download(WEIGHTS)
        if path is None:                             # VAD_NO_WEIGHTS=1: random weights (tests)
            return self
        sd = {k.removeprefix("module."): v for k, v in nets.safe_load(path).items()}
        sd = {k: v for k, v in sd.items() if not k.startswith("classifier.")}
        try:
            self.load_state_dict(sd)
        except RuntimeError as e:
            raise SystemExit(f"{path} does not fit OSNet ({str(e)[:300]}); delete it and download it again") from None
        return self


class ReID:
    """Appearance vectors of the people in one frame: ReID()(bgr_image, boxes) -> (n, 512),
    each of length 1, so `a @ b.T` is the cosine similarity of every pair."""

    def __init__(self, device=None, weights=True, batch=64):
        self.device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.net = OSNet()
        if weights:
            self.net.load_pretrained()
        self.net = self.net.to(self.device).eval()
        self.batch = batch
        self.mean = torch.tensor(MEAN, device=self.device).view(1, 3, 1, 1)
        self.std = torch.tensor(STD, device=self.device).view(1, 3, 1, 1)

    @staticmethod
    def crops(bgr, boxes) -> np.ndarray:
        """(n, 4) x0 y0 x1 y1 boxes in image pixels -> (n, 256, 128, 3) RGB crops."""
        H, W = bgr.shape[:2]
        out = np.zeros((len(boxes), CROP_H, CROP_W, 3), np.uint8)
        for i, (x0, y0, x1, y1) in enumerate(np.asarray(boxes, np.float64)):
            x0, y0 = int(np.clip(np.floor(x0), 0, W - 1)), int(np.clip(np.floor(y0), 0, H - 1))
            x1, y1 = int(np.clip(np.ceil(x1), x0 + 1, W)), int(np.clip(np.ceil(y1), y0 + 1, H))
            out[i] = cv2.cvtColor(cv2.resize(bgr[y0:y1, x0:x1], (CROP_W, CROP_H), interpolation=cv2.INTER_LINEAR),
                                  cv2.COLOR_BGR2RGB)
        return out

    @torch.no_grad()
    def __call__(self, bgr, boxes) -> np.ndarray:
        if len(boxes) == 0:
            return np.zeros((0, 512), np.float32)
        crops, feats = self.crops(bgr, boxes), []
        for i in range(0, len(crops), self.batch):
            x = torch.from_numpy(crops[i:i + self.batch]).to(self.device).permute(0, 3, 1, 2).float().div(255)
            with nets.autocast(self.device):
                feats.append(self.net((x - self.mean) / self.std).float())
        return F.normalize(torch.cat(feats), dim=1).cpu().numpy()


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="download the OSNet weights into weights/ and check they load")
    ap.add_argument("cmd", choices=["download"])
    ap.parse_args()
    net = OSNet().load_pretrained()
    print(f"ok: {nets.weight_path(WEIGHTS)} loads into OSNet x1.0 ({nets.n_params(net):,} parameters)")
