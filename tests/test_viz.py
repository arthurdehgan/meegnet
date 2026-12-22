import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch

from meegnet.network import EEGNet, MEEGNet
from meegnet.viz import (
    combine_planar_saliencies,
    compute_cams,
    compute_input_x_gradient,
    compute_saliency_maps,
    generate_saliency_figure,
    get_active_crop_transform,
    get_positive_negative_saliency,
    plot_temporal_cam,
)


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


def test_compute_input_x_gradient_shapes_and_modes():
    input_size = (3, 16, 128)
    net = _make_confident_eegnet(input_size=input_size, n_outputs=2)

    torch.manual_seed(42)
    candidates = torch.randn(64, *input_size) * 5.0
    with torch.no_grad():
        logits = net(candidates)
        diff = logits[:, 0] - logits[:, 1]
        scale = 10.0 / (diff.std() + 1e-6)
        net.classif[0].weight.mul_(scale)
        net.classif[0].bias[0] -= (diff * scale).median()
        probs = torch.softmax(net(candidates), dim=1)
    c0 = candidates[probs[:, 0] > 0.9][:3]
    c1 = candidates[probs[:, 1] > 0.9][:3]
    x_sub = torch.cat([c0, c1], dim=0)
    y_sub = torch.tensor([0] * len(c0) + [1] * len(c1))
    dataset = _DummyDataset({'sub-01': (x_sub, y_sub), 'sub-02': (x_sub, y_sub)})

    # Default collapsed mode='abs' -> (n_subjects, C, T)
    ixg_abs = compute_input_x_gradient(net, dataset, mode='abs', verbose=0)
    assert len(ixg_abs) == 2
    for class_attrs in ixg_abs:
        assert class_attrs.shape == (2, input_size[1], input_size[2])
        assert np.isfinite(class_attrs).all()
        assert class_attrs.min() >= 0.0

    # Per-sensor-type mode='positive' -> (n_subjects, S, C, T)
    ixg_pos = compute_input_x_gradient(net, dataset, mode='positive', collapse_sensor_types=False, verbose=0)
    for class_attrs in ixg_pos:
        assert class_attrs.shape == (2, input_size[0], input_size[1], input_size[2])
        assert class_attrs.min() >= 0.0

    # Works identically on MEEGNet (where layer 0 collapses spatial dim to H=1)
    mnet = MEEGNet(input_size, 2, n_linear=64).eval()
    with torch.no_grad():
        mnet.classif[1].bias.zero_()
        logits_m = mnet(candidates)
        diff_m = logits_m[:, 0] - logits_m[:, 1]
        scale_m = 10.0 / (diff_m.std() + 1e-6)
        mnet.classif[1].weight.mul_(scale_m)
        mnet.classif[1].bias[0] -= (diff_m * scale_m).median()
        probs_m = torch.softmax(mnet(candidates), dim=1)
    mc0 = candidates[probs_m[:, 0] > 0.9][:2]
    mc1 = candidates[probs_m[:, 1] > 0.9][:2]
    assert len(mc0) >= 1 and len(mc1) >= 1
    mdataset = _DummyDataset({'sub-01': (torch.cat([mc0, mc1], dim=0), torch.tensor([0] * len(mc0) + [1] * len(mc1)))})
    ixg_meegnet = compute_input_x_gradient(mnet, mdataset, mode='abs', verbose=0)
    for class_attrs in ixg_meegnet:
        assert class_attrs.shape == (1, input_size[1], input_size[2])
        # Verify spatial variation across sensors (not constant across all channels)
        assert class_attrs[0].std(axis=0).max() > 0.0

    with pytest.raises(ValueError, match='Unsupported mode'):
        compute_input_x_gradient(net, dataset, mode='bad', verbose=0)


def test_get_positive_negative_saliency_shared_scale():
    grad = np.array([[-4.0, 1.0], [2.0, -0.5]], dtype=np.float32)
    pos, neg = get_positive_negative_saliency(grad)
    assert np.allclose(pos - neg, grad / np.abs(grad).max())
    assert pos.min() >= 0.0 and neg.min() >= 0.0
    assert np.allclose(pos * neg, 0.0)

    # Zero array should not divide by zero
    zeros = np.zeros_like(grad)
    zpos, zneg = get_positive_negative_saliency(zeros)
    assert np.all(zpos == 0.0) and np.all(zneg == 0.0)


def test_compute_saliency_maps_multiclass_and_warning(tmp_path, caplog):
    input_size = (3, 16, 128)
    net = _make_confident_eegnet(input_size=input_size, n_outputs=3)
    net.train()  # Verify training mode is restored after compute_saliency_maps

    torch.manual_seed(0)
    x = torch.randn(3, *input_size)
    with torch.no_grad():
        preds = net(x).argmax(dim=1)

    class _SingleSubDataset:
        def __init__(self):
            self.subject_list = ['sub-01']
            self.target_labels = ['c0', 'c1', 'c2']
            self.data = x
            self.targets = preds

    with caplog.at_level('WARNING', logger='meegnet'):
        compute_saliency_maps(
            _SingleSubDataset(), net, str(tmp_path), threshold=0.0, labels=['c0', 'c1', 'c2'], epoched=True
        )

    assert net.training is True
    assert any('vanilla input gradients' in rec.message for rec in caplog.records)
    for lab in ('c0', 'c1', 'c2'):
        for stype in ('pos', 'neg'):
            assert (tmp_path / f'sub-01_{lab}_{stype}_sal_0.0confidence.npy').exists()


def test_generate_saliency_figure_edge_and_unsigned(tmp_path):
    rng = np.random.default_rng(1)
    # 3 classes, 2 sensor groups, 8 sensors, 400 samples (800 ms at 500 Hz)
    saliencies = {
        'c0': rng.uniform(0.0, 1.0, size=(1, 2, 8, 400)),
        'c1': rng.uniform(0.0, 1.0, size=(1, 2, 8, 400)),
        'c2': rng.uniform(0.0, 1.0, size=(1, 2, 8, 400)),
    }
    # Place clear peak near right edge to exercise topomap='window' right-edge clamp
    saliencies['c0'][0, 0, 0, 345] = 5.0
    angles = np.linspace(0, 2 * np.pi, 8, endpoint=False)
    radii = np.array([0.05, 0.03, 0.05, 0.03, 0.05, 0.03, 0.05, 0.03])
    pos_2d = np.column_stack([np.cos(angles) * radii, np.sin(angles) * radii])

    out_path = generate_saliency_figure(
        saliencies,
        info=pos_2d,
        save_path=str(tmp_path),
        suffix='test_edge',
        sensors=['MAG', 'GRAD'],
        sfreq=500,
        edge=100,
        cmap='viridis',
        stim_tick=150,
        show=False,
        topomap='window',
        time_unit='s',
        save_formats=('.png',),
    )
    assert out_path.endswith('test_edge_saliencies.png')
    assert (tmp_path / 'test_edge_saliencies.png').exists()


def test_combine_planar_saliencies():
    # Shape (1, 3, 2, 2): [MAG, PLANAR1, PLANAR2]
    arr = np.array(
        [
            [
                [[0.5, -0.5], [0.2, -0.2]],  # MAG
                [[-0.9, 0.9], [0.8, -0.8]],  # PLANAR1
                [[0.6, -0.6], [0.3, -0.4]],  # PLANAR2
            ]
        ],
        dtype=np.float32,
    )
    combined = combine_planar_saliencies(arr, method='max_abs')
    assert combined.shape == (1, 2, 2, 2)
    assert np.allclose(combined[:, 0], arr[:, 0])
    # Opposite signs: keeps largest magnitude with its sign (-0.9 and +0.9)
    # Same signs: keeps largest magnitude (+0.8 and -0.8)
    expected_grad = np.array([[[-0.9, 0.9], [0.8, -0.8]]], dtype=np.float32)
    assert np.allclose(combined[:, 1], expected_grad)

    combined_rms = combine_planar_saliencies(arr, method='rms')
    assert combined_rms.shape == (1, 2, 2, 2)
    assert np.allclose(combined_rms[:, 0], np.abs(arr[:, 0]))
    assert np.allclose(combined_rms[:, 1], np.sqrt((arr[:, 1] ** 2 + arr[:, 2] ** 2) / 2.0))

    with pytest.raises(ValueError, match='Unsupported method'):
        combine_planar_saliencies(arr, method='invalid')
