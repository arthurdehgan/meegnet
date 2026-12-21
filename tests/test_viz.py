import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch

from meegnet.network import EEGNet
from meegnet.viz import compute_cams, get_active_crop_transform, plot_temporal_cam


class _DummyDataset:
    """Minimal EpochedDataset stub compatible with ``compute_cams``."""

    def __init__(self, subject_data: dict, target_labels=('auditory', 'visual')):
        self.subject_list = list(subject_data.keys())
        self._subject_data = subject_data
        self._target_labels = list(target_labels)
        # Match EpochedDataset.preload(): target_labels is None until load() runs
        self.target_labels = None
        self.data_path = ''
        self.data = []
        self.targets = []

    def load(self, data_path, one_sub=None, verbose=0):
        x, y = self._subject_data[one_sub]
        self.data = x
        self.targets = y
        self.target_labels = list(self._target_labels)

    def __len__(self):
        return len(self.data)


def _make_confident_eegnet(input_size=(3, 16, 128), n_outputs=2):
    """Build a small EEGNet with deterministic weights that yields >0.9 confidence."""
    torch.manual_seed(0)
    net = EEGNet(input_size, n_outputs)
    net.eval()
    with torch.no_grad():
        net.classif[0].weight.mul_(20.0)
        net.classif[0].bias.zero_()
    return net


def test_get_active_crop_transform_eegnet_layers():
    net = EEGNet((3, 102, 400), 2).eval()

    crop0 = get_active_crop_transform([net.feature_extraction[0]])
    assert crop0 is not None
    x0 = torch.zeros(2, 16, 104, 401)
    assert tuple(crop0(x0).shape) == (2, 16, 102, 401)

    crop7 = get_active_crop_transform([net.feature_extraction[7]])
    assert crop7 is not None
    x7 = torch.zeros(2, 32, 7, 117)
    assert tuple(crop7(x7).shape) == (2, 32, 3, 101)

    # Standard conv without dead zero-padding should return None
    plain_conv = torch.nn.Conv2d(3, 8, kernel_size=(3, 3), padding=(1, 1))
    assert get_active_crop_transform([plain_conv]) is None


def test_compute_cams_hirescam_and_temporal_gradcam():
    input_size = (3, 16, 128)
    net = _make_confident_eegnet(input_size=input_size, n_outputs=2)

    torch.manual_seed(42)
    candidates = torch.randn(64, *input_size) * 5.0
    with torch.no_grad():
        logits = net(candidates)
        diff = logits[:, 0] - logits[:, 1]
        # Scale and center logit difference so both classes have high-confidence (>0.9) samples
        scale = 10.0 / (diff.std() + 1e-6)
        net.classif[0].weight.mul_(scale)
        net.classif[0].bias[0] -= (diff * scale).median()
        probs = torch.softmax(net(candidates), dim=1)
    c0 = candidates[probs[:, 0] > 0.9][:3]
    c1 = candidates[probs[:, 1] > 0.9][:3]
    assert len(c0) >= 1 and len(c1) >= 1

    x_sub = torch.cat([c0, c1], dim=0)
    y_sub = torch.tensor([0] * len(c0) + [1] * len(c1))
    dataset = _DummyDataset({'sub-01': (x_sub, y_sub), 'sub-02': (x_sub, y_sub)})

    # Default method is HiResCAM on pre-spatial-mixing layer 0 -> (n_subjects, C, T)
    hires_cams = compute_cams(net, [net.feature_extraction[0]], dataset, verbose=0)
    assert len(hires_cams) == 2
    for class_cams in hires_cams:
        assert class_cams.shape == (2, input_size[1], input_size[2])
        assert np.isfinite(class_cams).all()
        assert class_cams.min() >= 0.0

    # Timing-only GradCAM on layer 7 -> (n_subjects, T)
    temporal_cams = compute_cams(
        net, [net.feature_extraction[7]], dataset, method='GradCAM', temporal_only=True, verbose=0
    )
    assert len(temporal_cams) == 2
    for class_cams in temporal_cams:
        assert class_cams.shape == (2, input_size[2])
        assert np.isfinite(class_cams).all()
        assert class_cams.min() >= 0.0


def test_compute_cams_invalid_method():
    net = _make_confident_eegnet()
    dataset = _DummyDataset({'sub-01': (torch.zeros(1, 3, 16, 128), torch.tensor([0]))})
    with pytest.raises(ValueError, match='Unsupported CAM method'):
        compute_cams(net, [net.feature_extraction[0]], dataset, method='invalid', verbose=0)


def test_plot_temporal_cam_saves_figure(tmp_path):
    rng = np.random.default_rng(0)
    cams = [rng.uniform(0, 1, size=(5, 400)), rng.uniform(0, 1, size=(5, 400))]
    fig = plot_temporal_cam(
        cams, labels=['Auditory', 'Visual'], sfreq=500, stim_tick=75, name='demo', out_path=str(tmp_path), show=False
    )
    assert fig is not None
    assert (tmp_path / 'demo_temporal_GradCAM.png').exists()
    plt.close(fig)
