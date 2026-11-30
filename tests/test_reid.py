"""Our OSNet (src/models/reid.py) gives the same output as torchreid's own osnet.py with the same
weights, and the ReID helper turns person boxes into unit-length appearance vectors."""
import importlib.util
from pathlib import Path

import numpy as np
import pytest
import torch

from src.models import nets, reid

REF = Path(__file__).resolve().parents[1] / "third_party" / "deep-person-reid" / "torchreid" / "models" / "osnet.py"


def _reference():
    if not REF.exists():
        pytest.skip("run `python third_party/fetch.py` to get torchreid's osnet.py")
    spec = importlib.util.spec_from_file_location("torchreid_osnet", REF)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("width,name", [(1.0, "osnet_x1_0"), (0.25, "osnet_x0_25")])
def test_osnet_equals_torchreid(width, name):
    torch.manual_seed(0)
    ref = getattr(_reference(), name)(num_classes=10, pretrained=False)
    for m in ref.modules():                          # non-trivial batch-norm statistics
        if isinstance(m, (torch.nn.BatchNorm2d, torch.nn.BatchNorm1d)):
            m.running_mean.uniform_(-0.5, 0.5)
            m.running_var.uniform_(0.5, 2)
    ref.eval()
    mine = reid.OSNet(width).eval()
    mine.load_state_dict({k: v for k, v in ref.state_dict().items() if not k.startswith("classifier.")})
    x = torch.randn(3, 3, reid.CROP_H, reid.CROP_W)
    with torch.no_grad():
        assert torch.allclose(mine(x), ref(x), atol=1e-5)


def test_osnet_size_and_checkpoint_loading(tmp_path):
    assert nets.n_params(reid.OSNet()) == 2_169_508          # x1.0 without the identity classifier
    assert nets.n_params(reid.OSNet(0.25)) == 201_864
    sd = {"module." + k: v for k, v in reid.OSNet().state_dict().items()}   # a torchreid checkpoint:
    sd["module.classifier.weight"] = torch.zeros(4101, 512)                 # DataParallel names + classifier
    torch.save(sd, tmp_path / "w.pth")
    reid.OSNet().load_pretrained(tmp_path / "w.pth")


def test_reid_vectors():
    r = reid.ReID(torch.device("cpu"), weights=False)
    img = np.random.default_rng(0).integers(0, 255, (360, 640, 3), dtype=np.uint8)
    boxes = np.array([[10, 20, 60, 150], [-5, -5, 30, 400], [600, 300, 700, 380], [100, 100, 100.4, 100.2]])
    f = r(img, boxes)                                   # boxes partly outside / tiny: still a crop each
    assert f.shape == (4, 512) and f.dtype == np.float32
    assert np.allclose(np.linalg.norm(f, axis=1), 1, atol=1e-4)
    assert r(img, np.zeros((0, 4))).shape == (0, 512)
