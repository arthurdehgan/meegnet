import matplotlib

matplotlib.use('Agg')

import matplotlib.pyplot as plt
import numpy as np
import pytest
import torch

from meegnet.network import MLP, EEGNet, LfCNN, MEEGNet, Model, VarCNN
from meegnet.viz import (
    combine_planar_saliencies,
    compute_cams,
    compute_haufe_patterns,
    compute_input_x_gradient,
    compute_saliency_maps,
    compute_temporal_rf_times,
    find_last_feature_layer,
    find_spatial_conv_layer,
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


def test_get_feature_weights_includes_depthwise_and_separable(tmp_path):
    meeg_model = Model('test_meeg', 'meegnet', (3, 16, 128), 2, save_path=str(tmp_path), device='cpu')
    meeg_weights = meeg_model.get_feature_weights()
    assert len(meeg_weights) == 4
    assert meeg_weights[0].shape == (100, 3, 16, 1)

    eeg_model = Model('test_eeg', 'eegnet', (3, 16, 128), 2, save_path=str(tmp_path), device='cpu')
    eeg_weights = eeg_model.get_feature_weights()
    shapes = [w.shape for w in eeg_weights]
    # DepthwiseConv2d spatial filter (32, 1, 16, 1) and SeparableConv2d (32, 1, 1, 16) + (32, 32, 1, 1)
    assert (32, 1, 16, 1) in shapes
    assert (32, 1, 1, 16) in shapes
    assert (32, 32, 1, 1) in shapes


def test_find_spatial_and_last_feature_layers():
    meegnet = MEEGNet((3, 102, 400), 2, n_linear=64)
    assert find_spatial_conv_layer(meegnet)[0] == 0
    assert find_last_feature_layer(meegnet, post_activation=False)[0] == 8
    assert find_last_feature_layer(meegnet, post_activation=True)[0] == 10

    eegnet = EEGNet((3, 102, 400), 2)
    assert find_spatial_conv_layer(eegnet)[0] == 2
    assert find_last_feature_layer(eegnet, post_activation=False)[0] == 7
    assert find_last_feature_layer(eegnet, post_activation=True)[0] == 9

    varcnn = VarCNN((3, 102, 400), 2)
    assert find_spatial_conv_layer(varcnn)[0] == 0

    lfcnn = LfCNN((3, 102, 400), 2)
    assert find_spatial_conv_layer(lfcnn)[0] == 0

    mlp = MLP((3, 16, 64), 2, {'mlp_width': 32, 'mlp_depth': 2, 'mlp_dropout': 0.5})
    with pytest.raises(ValueError, match='No spatial convolutional layer'):
        find_spatial_conv_layer(mlp)
    with pytest.raises(ValueError, match='No convolutional layer'):
        find_last_feature_layer(mlp)


def test_compute_temporal_rf_times_matches_forward_shapes_and_offsets():
    meegnet = MEEGNet((3, 102, 400), 2, n_linear=64).eval()
    # Layer 8 (last conv): 400 -> 338, receptive field [t, t+62], center at t + 31 (+62 ms at 500 Hz)
    times_l8 = compute_temporal_rf_times(list(meegnet.feature_extraction)[:9], n_samples=400, sfreq=500, stim_tick=75)
    assert len(times_l8) == 338
    assert np.isclose(times_l8[0], (31.0 - 75.0) / 500.0)
    assert np.isclose(times_l8[-1], (337.0 + 31.0 - 75.0) / 500.0)

    # Layer 10 (post-MaxPool+ReLU): 400 -> 319, center at t + 40.5
    times_l10 = compute_temporal_rf_times(list(meegnet.feature_extraction)[:11], n_samples=400, sfreq=500, stim_tick=75)
    assert len(times_l10) == 319
    assert np.isclose(times_l10[0], (40.5 - 75.0) / 500.0)

    # Verify EEGNet layer 9 (ELU after SeparableConv2d) matches actual forward output width
    eegnet = EEGNet((3, 102, 400), 2).eval()
    with torch.no_grad():
        x = torch.zeros(1, 3, 102, 400)
        for layer in list(eegnet.feature_extraction)[:10]:
            x = layer(x)
    times_eeg = compute_temporal_rf_times(list(eegnet.feature_extraction)[:10], n_samples=400, sfreq=500, stim_tick=75)
    assert len(times_eeg) == x.shape[-1]


def test_compute_haufe_patterns_exact_recovery_and_architectures():
    # Synthetic linear generative model X = A_true @ S + eps (with correlated noise)
    # Backward demixing W cancels noise so W != A_true, whereas Haufe recovers A_true.
    rng = np.random.default_rng(7)
    n_sensors, n_channels, n_filters = 2, 6, 3
    dim = n_sensors * n_channels
    n_trials, n_time = 40, 100
    n_total = n_trials * n_time

    a_true = rng.normal(size=(dim, n_filters))
    s_true = rng.normal(size=(n_filters, n_total))
    noise_mix = rng.normal(size=(dim, dim))
    eps = 0.25 * (noise_mix @ rng.normal(size=(dim, n_total)))
    x_flat = a_true @ s_true + eps

    # Optimal linear demixing W = Cov(X)^{-1} A_true (A_true^T Cov(X)^{-1} A_true)^{-1}
    x_c = x_flat - x_flat.mean(axis=1, keepdims=True)
    cov_x = (x_c @ x_c.T) / (n_total - 1)
    cov_x_inv = np.linalg.inv(cov_x)
    w_demix = cov_x_inv @ a_true @ np.linalg.inv(a_true.T @ cov_x_inv @ a_true)

    class _LinearSpatialNet(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.input_size = (n_sensors, n_channels, n_time)
            conv = torch.nn.Conv2d(n_sensors, n_filters, (n_channels, 1), bias=False)
            with torch.no_grad():
                conv.weight.copy_(torch.from_numpy(w_demix.T.reshape(n_filters, n_sensors, n_channels, 1)).float())
            self.feature_extraction = torch.nn.Sequential(conv)

    net = _LinearSpatialNet()
    x_4d = x_flat.reshape(n_sensors, n_channels, n_trials, n_time).transpose(2, 0, 1, 3)
    recovered = compute_haufe_patterns(net, x_4d, joint_sensors=True, reg=1e-8)
    assert recovered.shape == (n_filters, n_sensors, n_channels)
    a_expected = a_true.T.reshape(n_filters, n_sensors, n_channels)
    # Cosine similarity between recovered Haufe pattern and ground-truth A_true should be ~1
    for k in range(n_filters):
        cos_sim = np.dot(recovered[k].ravel(), a_expected[k].ravel()) / (
            np.linalg.norm(recovered[k]) * np.linalg.norm(a_expected[k])
        )
        assert cos_sim > 0.99

    # Verify MEEGNet (joint and per-sensor) and EEGNet (depthwise) + training-mode preservation
    data_small = torch.randn(4, 3, 16, 128)
    meegnet = MEEGNet((3, 16, 128), 2, n_linear=64)
    meegnet.train()
    pat_joint = compute_haufe_patterns(meegnet, data_small, joint_sensors=True)
    pat_sep = compute_haufe_patterns(meegnet, data_small, joint_sensors=False)
    assert meegnet.training is True
    assert pat_joint.shape == (100, 3, 16)
    assert pat_sep.shape == (100, 3, 16)
    assert np.isfinite(pat_joint).all() and np.isfinite(pat_sep).all()

    eegnet = EEGNet((3, 16, 128), 2)
    eegnet.train()
    pat_eeg = compute_haufe_patterns(eegnet, data_small)
    assert eegnet.training is True
    assert pat_eeg.shape == (32, 1, 16)
    assert np.isfinite(pat_eeg).all()
