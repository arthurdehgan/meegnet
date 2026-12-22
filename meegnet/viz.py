import os
import mne
import logging
import copy
import torch
from mne.viz import plot_topomap
from torch.autograd import Variable
from torchvision import models
import numpy as np
from PIL import Image
import matplotlib as mpl
import matplotlib.pyplot as plt
import matplotlib.cm as mpl_color_map
from matplotlib.gridspec import GridSpec
from collections.abc import Iterable
from joblib import Parallel, delayed
from meegnet.layer import DepthwiseConv2d, SeparableConv2d
from meegnet.utils import compute_psd, cuda_check
from pytorch_grad_cam import GradCAM, GuidedBackpropReLUModel, HiResCAM
from pytorch_grad_cam.utils.model_targets import ClassifierOutputTarget
from pytorch_grad_cam.utils.image import preprocess_image, scale_cam_image, show_cam_on_image
import torch.nn.functional as F
import cv2
from mpl_toolkits.axes_grid1 import make_axes_locatable


LOG = logging.getLogger('meegnet')
mne.set_log_level(False)


def compute_saliency_maps(dataset, net, sal_path, threshold=0.95, labels=None, epoched=False):
    """
    Compute and save gradient-based saliency maps for high-confidence predictions.

    Uses ``GuidedBackpropReLUModel`` when the network contains ``nn.ReLU`` layers;
    for networks without ``nn.ReLU`` (such as ``EEGNet``, which uses ``nn.ELU``),
    this computes vanilla input gradients (``d(y_c)/dx``) and logs a warning.

    Parameters
    ----------
    dataset : EpochedDataset
        Loaded single-subject dataset.
    net : nn.Module
        Trained PyTorch neural network.
    sal_path : str
        Directory where positive and negative saliency ``.npy`` files are saved.
    threshold : float, optional
        Minimum softmax confidence required to include a correctly predicted trial.
        Defaults to 0.95.
    labels : list of str, optional
        Class label names used in output filenames. Defaults to ``dataset.target_labels``.
    epoched : bool, optional
        Whether to separate and save saliency maps per target class. Defaults to False.
    """
    try:
        device = next(net.parameters()).device
    except StopIteration:
        device = torch.device(cuda_check())

    if not any(isinstance(m, torch.nn.ReLU) for m in net.modules()):
        LOG.warning('No nn.ReLU layers found in model; GuidedBackpropReLUModel will compute vanilla input gradients.')

    was_training = net.training
    GBP = GuidedBackpropReLUModel(net, device=device)

    if labels is None:
        labels = dataset.target_labels

    # Load all trials and corresponding labels for a specific subject.
    data = dataset.data
    targets = dataset.targets
    if epoched:
        target_saliencies = [[[], []] for _ in range(len(labels))]
    else:
        target_saliencies = [[], []]

    try:
        # For each trial with associated label:
        for trial, label in zip(data, targets):
            X = trial
            while len(X.shape) < 4:
                X = X[np.newaxis, :]
            X = X.float().to(device)
            # Compute predictions of the trained network, and confidence
            with torch.no_grad():
                preds = torch.nn.Softmax(dim=1)(net(X)).cpu()
            pred = preds.argmax().item()
            confidence = preds.max().item()
            label = int(label)

            # If the confidence reaches desired threshold
            if confidence >= threshold and pred == label:
                # Compute gradient saliency for given label projected on given data X
                guided_grads = GBP(X, label)
                guided_grads = np.rollaxis(guided_grads, 2, 0)
                # Compute saliencies
                pos_saliency, neg_saliency = get_positive_negative_saliency(guided_grads)

                # Depending on the task, add saliencies in lists
                if epoched:
                    target_saliencies[label][0].append(pos_saliency)
                    target_saliencies[label][1].append(neg_saliency)
                else:
                    target_saliencies[0].append(pos_saliency)
                    target_saliencies[1].append(neg_saliency)
    finally:
        net.train(was_training)

    # With all saliencies computed, we save them in the specified save-path
    n_saliencies = 0
    if epoched:
        n_saliencies += sum(len(target_saliencies[i][0]) for i in range(len(target_saliencies)))
    else:
        n_saliencies += len(target_saliencies[0])

    sub = dataset.subject_list[0]
    LOG.info(f'{n_saliencies} saliency maps computed for {sub}')
    for j, sal_type in enumerate(('pos', 'neg')):
        if epoched:
            for i, _ in enumerate(labels):
                sal_filepath = os.path.join(sal_path, f'{sub}_{labels[i]}_{sal_type}_sal_{threshold}confidence.npy')
                np.save(sal_filepath, np.array(target_saliencies[i][j]))
        else:
            sal_filepath = os.path.join(sal_path, f'{sub}_{sal_type}_sal_{threshold}confidence.npy')
            np.save(sal_filepath, np.array(target_saliencies[j]))


def convert_to_grayscale(im_as_arr):
    """
    Convert a 3D image or gradient array to grayscale.

    Parameters
    ----------
    im_as_arr : np.ndarray
        RGB/3D image array with shape ``(D, W, H)``.

    Returns
    -------
    np.ndarray
        Grayscale image array with shape ``(1, W, H)``.
    """
    grayscale_im = np.sum(np.abs(im_as_arr), axis=0)
    im_max = np.percentile(grayscale_im, 99)
    im_min = np.min(grayscale_im)
    grayscale_im = np.clip((grayscale_im - im_min) / (im_max - im_min), 0, 1)
    grayscale_im = np.expand_dims(grayscale_im, axis=0)
    return grayscale_im


def save_gradient_images(gradient, file_name):
    """
    Normalize and export a gradient array as a JPEG image.

    Parameters
    ----------
    gradient : np.ndarray
        Gradient array of shape ``(3, H, W)``.
    file_name : str
        Output file path without extension.
    """
    if not os.path.exists('../results'):
        os.makedirs('../results')
    # Normalize
    gradient = gradient - gradient.min()
    gradient /= gradient.max()
    # Save image
    # path_to_file = os.path.join("../results", file_name + ".jpg")
    path_to_file = os.path.join(file_name + '.jpg')
    save_image(gradient, path_to_file)


def save_class_activation_images(org_img, activation_map, file_name):
    """
    Save class activation maps (colored, overlaid on image, and grayscale).

    Parameters
    ----------
    org_img : PIL.Image.Image
        Original image.
    activation_map : np.ndarray
        Grayscale activation map (values in ``[0, 255]``).
    file_name : str
        Base filename for the exported images.
    """
    if not os.path.exists('../results'):
        os.makedirs('../results')
    # Grayscale activation map
    heatmap, heatmap_on_image = apply_colormap_on_image(org_img, activation_map, 'hsv')
    # Save colored heatmap
    path_to_file = os.path.join('../results', file_name + '_Cam_Heatmap.png')
    save_image(heatmap, path_to_file)
    # Save heatmap on iamge
    path_to_file = os.path.join('../results', file_name + '_Cam_On_Image.png')
    save_image(heatmap_on_image, path_to_file)
    # SAve grayscale heatmap
    path_to_file = os.path.join('../results', file_name + '_Cam_Grayscale.png')
    save_image(activation_map, path_to_file)


def apply_colormap_on_image(org_im, activation, colormap_name):
    """
    Apply a matplotlib colormap to an activation map and overlay it on an image.

    Parameters
    ----------
    org_im : PIL.Image.Image
        Original image.
    activation : np.ndarray
        Grayscale activation map (values in ``[0, 255]``).
    colormap_name : str
        Name of the matplotlib colormap.

    Returns
    -------
    tuple of PIL.Image.Image
        ``(no_trans_heatmap, heatmap_on_image)``.
    """
    # Get colormap
    color_map = mpl_color_map.get_cmap(colormap_name)
    no_trans_heatmap = color_map(activation)
    # Change alpha channel in colormap to make sure original image is displayed
    heatmap = copy.copy(no_trans_heatmap)
    heatmap[:, :, 3] = 0.4
    heatmap = Image.fromarray((heatmap * 255).astype(np.uint8))
    no_trans_heatmap = Image.fromarray((no_trans_heatmap * 255).astype(np.uint8))

    # Apply heatmap on iamge
    heatmap_on_image = Image.new('RGBA', org_im.size)
    heatmap_on_image = Image.alpha_composite(heatmap_on_image, org_im.convert('RGBA'))
    heatmap_on_image = Image.alpha_composite(heatmap_on_image, heatmap)
    return no_trans_heatmap, heatmap_on_image


def format_np_output(np_arr):
    """
    Convert a 2D or 3D NumPy array to an ``uint8`` ``(H, W, 3)`` array saveable by PIL.

    Parameters
    ----------
    np_arr : np.ndarray
        Array of shape ``(H, W)``, ``(1, H, W)``, or ``(3, H, W)``.

    Returns
    -------
    np.ndarray
        Formatted ``uint8`` image array of shape ``(H, W, 3)``.
    """
    # Phase/Case 1: The np arr only has 2 dimensions
    # Result: Add a dimension at the beginning
    if len(np_arr.shape) == 2:
        np_arr = np.expand_dims(np_arr, axis=0)
    # Phase/Case 2: Np arr has only 1 channel (assuming first dim is channel)
    # Result: Repeat first channel and convert 1xWxH to 3xWxH
    if np_arr.shape[0] == 1:
        np_arr = np.repeat(np_arr, 3, axis=0)
    # Phase/Case 3: Np arr is of shape 3xWxH
    # Result: Convert it to WxHx3 in order to make it saveable by PIL
    if np_arr.shape[0] == 3:
        np_arr = np_arr.transpose(1, 2, 0)
    # Phase/Case 4: NP arr is normalized between 0-1
    # Result: Multiply with 255 and change type to make it saveable by PIL
    if np.max(np_arr) <= 1:
        np_arr = (np_arr * 255).astype(np.uint8)
    return np_arr


def save_image(im, path):
    """
    Save a NumPy array or PIL image to disk.

    Parameters
    ----------
    im : np.ndarray or PIL.Image.Image
        Image array of shape ``(D, H, W)`` or PIL image instance.
    path : str
        Destination file path.
    """
    if isinstance(im, (np.ndarray, np.generic)):
        im = format_np_output(im)
        im = Image.fromarray(im)
    im.save(path)


def preprocess_image(pil_im, resize_im=True):
    """
    Preprocess an image for ImageNet-trained CNNs.

    Parameters
    ----------
    pil_im : PIL.Image.Image or np.ndarray
        PIL image or NumPy array to process.
    resize_im : bool, optional
        Whether to resize the image to ``(224, 224)``. Defaults to True.

    Returns
    -------
    torch.Tensor
        Normalized float tensor of shape ``(1, 3, H, W)`` with ``requires_grad=True``.
    """
    # mean and std list for channels (Imagenet)
    mean = [0.485, 0.456, 0.406]
    std = [0.229, 0.224, 0.225]

    # ensure or transform incoming image to PIL image
    if type(pil_im) is not Image.Image:
        try:
            pil_im = Image.fromarray(pil_im)
        except Exception as _:
            print('could not transform PIL_img to a PIL Image object. Please check input.')

    # Resize image
    if resize_im:
        pil_im = pil_im.resize((224, 224), Image.ANTIALIAS)

    im_as_arr = np.float32(pil_im)
    im_as_arr = im_as_arr.transpose(2, 0, 1)  # Convert array to D,W,H
    # Normalize the channels
    for channel, _ in enumerate(im_as_arr):
        im_as_arr[channel] /= 255
        im_as_arr[channel] -= mean[channel]
        im_as_arr[channel] /= std[channel]
    # Convert to float tensor
    im_as_ten = torch.from_numpy(im_as_arr).float()
    # Add one more channel to the beginning. Tensor shape = 1,3,224,224
    im_as_ten.unsqueeze_(0)
    # Convert to Pytorch variable
    im_as_var = Variable(im_as_ten, requires_grad=True)
    return im_as_var


def recreate_image(im_as_var):
    """
    Invert ImageNet normalization on a PyTorch tensor to reconstruct an RGB image.

    Parameters
    ----------
    im_as_var : torch.Tensor
        Normalized image tensor of shape ``(1, 3, H, W)``.

    Returns
    -------
    np.ndarray
        Reconstructed ``uint8`` image array of shape ``(H, W, 3)``.
    """
    reverse_mean = [-0.485, -0.456, -0.406]
    reverse_std = [1 / 0.229, 1 / 0.224, 1 / 0.225]
    recreated_im = copy.copy(im_as_var.data.numpy()[0])
    for c in range(3):
        recreated_im[c] /= reverse_std[c]
        recreated_im[c] -= reverse_mean[c]
    recreated_im[recreated_im > 1] = 1
    recreated_im[recreated_im < 0] = 0
    recreated_im = np.round(recreated_im * 255)

    recreated_im = np.uint8(recreated_im).transpose(1, 2, 0)
    return recreated_im


def choose_best_window(data, fs=500, w_size=300):
    """
    Select the highest-saliency temporal window index for each channel or trial.

    Parameters
    ----------
    data : np.ndarray
        Array of shape ``(k, n_samples)``, where ``k`` is the sensor or trial dimension.
    fs : int, optional
        Sampling frequency in Hz. Defaults to 500.
    w_size : int, optional
        Window size in milliseconds. Defaults to 300.

    Returns
    -------
    list
        Best window start index (or tuple of indices / None) per row of ``data``.
    """
    # Generate masks over time samples where sample is superior to 2x std of the vector
    masks = [dat >= (np.mean(dat) + np.std(dat) * 2) for dat in data]
    w_size = int(w_size * fs / 1000)
    best_window_idx = Parallel(n_jobs=-1)(delayed(best_window)(mask, w_size) for mask in masks)
    return best_window_idx


def best_window(mask, w_size):
    """Find the sliding window start index maximizing True counts in a boolean mask."""
    # create an array of all the possible windows in the trial with their mask values
    windows = np.array([mask[i : i + w_size] for i in range(len(mask) - w_size)])
    # get the sum of mask values in each windows. High number indicates lots of True values
    values = [sum(window) for window in windows]
    if max(values) == 0:
        return None
    # best window is where the values are the highest
    best_window_index = np.where(values == max(values))[0]
    # below is to handle if there are multiple best windows with the same values, in which case we
    # try to check if they overlap, and keep only if they are separated.
    if len(best_window_index) > 1:
        idx_range = best_window_index[-1] - best_window_index[0]
        # duration betweeen first and last window must be w_size/2
        if idx_range <= int(w_size / 2):
            # Then best would be in the middle of all this
            best = int(len(best_window_index) / 2)
            return best_window_index[best]
        elif idx_range <= w_size:
            return (best_window_index[0], best_window_index[-1])
        else:
            best = int(len(best_window_index) / 2)
            return (best_window_index[0], best, best_window_index[-1])
    else:
        # only one window, just add it.
        return best_window_index[0]


def compute_single_sal_psd(index, trial, w_size, fs):
    """Compute band-averaged PSD on the salient window(s) of a single trial."""
    if isinstance(index, Iterable):
        tmp = []
        for idx in index:
            window = trial[idx : idx + w_size]
            while len(window.shape) < 3:
                window = window[np.newaxis, :]
            tmp.append(compute_psd(window, fs=fs))
        return np.mean(tmp, axis=0)
    else:
        if index is not None:
            window = trial[index : index + w_size]
            while len(window.shape) < 3:
                window = window[np.newaxis, :]
            return compute_psd(window, fs=fs)
        else:
            return [None] * 7


def compute_saliency_based_psd(saliency, trial, w_size, fs):
    """Compute saliency-guided PSD across channels for a trial."""
    chan_data = []
    for i, chan in enumerate(saliency):
        windows_idx = choose_best_window(chan, fs, w_size)
        transformed_data = Parallel(n_jobs=1)(
            delayed(compute_single_sal_psd)(index, trial[i, j], w_size, fs) for j, index in enumerate(windows_idx)
        )
        chan_data.append(np.array(transformed_data).squeeze())
    return np.array(chan_data)


def combine_planar_saliencies(saliency, method='max_abs'):
    """
    Combine orthogonal planar gradiometer saliency channels (``PLANAR1`` and ``PLANAR2``)
    into a single ``GRAD`` channel alongside ``MAG`` for visualization.

    .. warning::
        Combining orthogonal planar gradiometers into a single signed map is intended
        for **visual purposes only** and may hide or attenuate some saliencies (for
        example, when ``PLANAR1`` and ``PLANAR2`` carry strong opposite-sign gradients
        at the same site/time, only the larger-magnitude channel is retained). For
        full fidelity on signed maps, plot ``PLANAR1`` and ``PLANAR2`` separately; for
        rotation-invariant unsigned maps, use ``method='rms'``.

    Parameters
    ----------
    saliency : np.ndarray
        Saliency array whose sensor-type axis (axis ``-3``) has length 3 in the order
        ``(MAG, PLANAR1, PLANAR2)``, e.g. shape ``(3, C, T)`` or ``(N, 3, C, T)``.
    method : {'max_abs', 'rms'}, optional
        - ``'max_abs'`` (default): signed max-by-magnitude — keeps whichever of
          ``PLANAR1`` or ``PLANAR2`` has the larger absolute value, preserving its sign.
          Works for both opposite-sign and same-sign pairs.
        - ``'rms'``: rotation-invariant unsigned RMS
          ``sqrt((PLANAR1**2 + PLANAR2**2) / 2)`` alongside ``abs(MAG)``.

    Returns
    -------
    np.ndarray
        Combined saliency array with sensor-type axis of length 2 ``(MAG, GRAD)``.
    """
    if method not in ('max_abs', 'rms'):
        raise ValueError(f"Unsupported method '{method}'. Expected 'max_abs' or 'rms'.")
    arr = np.asarray(saliency)
    if arr.ndim < 3 or arr.shape[-3] != 3:
        raise ValueError(f'Expected saliency with shape (..., 3, C, T), got {arr.shape}.')
    mag = arr[..., 0, :, :]
    p1 = arr[..., 1, :, :]
    p2 = arr[..., 2, :, :]
    if method == 'max_abs':
        # Visual-only aggregation: keeps the larger-magnitude planar channel (with its sign);
        # may hide saliencies when orthogonal planar coils both carry strong signals.
        grad = np.where(np.abs(p1) >= np.abs(p2), p1, p2)
        return np.stack([mag, grad], axis=-3)
    grad_rms = np.sqrt((p1**2 + p2**2) / 2.0)
    return np.stack([np.abs(mag), grad_rms], axis=-3)


def get_positive_negative_saliency(gradient, shared_scale=True):
    """
    Split a gradient array into normalized positive and negative saliency maps.

    Parameters
    ----------
    gradient : np.ndarray
        Gradient array of the operation to visualize.
    shared_scale : bool, optional
        If True (default), normalize both positive and negative parts by the same
        maximum absolute gradient ``np.abs(gradient).max()`` so that
        ``pos_saliency - neg_saliency`` preserves the exact signed gradient up to
        a single positive scalar. If False, normalize positive and negative parts
        independently to ``[0, 1]``.

    Returns
    -------
    tuple of np.ndarray
        ``(pos_saliency, neg_saliency)`` in ``[0, 1]``.
    """
    if shared_scale:
        max_abs = np.abs(gradient).max()
        if max_abs > 0:
            pos_saliency = np.maximum(0, gradient) / max_abs
            neg_saliency = np.maximum(0, -gradient) / max_abs
        else:
            pos_saliency = np.zeros_like(gradient)
            neg_saliency = np.zeros_like(gradient)
        return pos_saliency, neg_saliency
    pos_max = gradient.max()
    neg_min = gradient.min()
    pos_saliency = np.maximum(0, gradient) / pos_max if pos_max > 0 else np.zeros_like(gradient)
    neg_saliency = np.maximum(0, -gradient) / -neg_min if neg_min < 0 else np.zeros_like(gradient)
    return pos_saliency, neg_saliency


def get_example_params(example_index):
    """
    Load sample image, preprocessed tensor, target class, and pretrained AlexNet for demos.

    Parameters
    ----------
    example_index : int
        Index of the example image to load (0, 1, or 2).

    Returns
    -------
    tuple
        ``(original_image, prep_img, target_class, file_name_to_export, pretrained_model)``.
    """
    # Pick one of the examples
    example_list = (
        ('../input_images/snake.jpg', 56),
        ('../input_images/cat_dog.png', 243),
        ('../input_images/spider.png', 72),
    )
    img_path = example_list[example_index][0]
    target_class = example_list[example_index][1]
    file_name_to_export = img_path[img_path.rfind('/') + 1 : img_path.rfind('.')]
    # Read image
    original_image = Image.open(img_path).convert('RGB')
    # Process image
    prep_img = preprocess_image(original_image)
    # Define model
    pretrained_model = models.alexnet(pretrained=True)
    return (original_image, prep_img, target_class, file_name_to_export, pretrained_model)


def make_gif(image_list, output=None, duration=100, loop=0):
    """Create an animated GIF from a sequence of image file paths."""
    if output is None:
        output = '.'.join(image_list[0].split('.')[:-1] + ['gif'])
    frames = [Image.open(image) for image in image_list]
    frame_one = frames[0]
    frame_one.save(output, format='GIF', append_images=frames, save_all=True, duration=duration, loop=loop)


def avg_range(arr: list):
    """Compute average pairwise max-min range of a sequence."""
    length = int(len(arr) / 2)
    return rec_avg_range(list(arr), length)


def rec_avg_range(arr: list, length: int):
    """Recursive helper for :func:`avg_range`."""
    if len(arr) <= 1:
        return 0
    argmax = np.argmax(arr)
    max = arr.pop(argmax)
    argmin = np.argmin(arr)
    min = arr.pop(argmin)
    range = (max - min) / length
    return range + rec_avg_range(arr, length)


def _unit_test_avg_range():
    liste = [18, -8, -6, 3, -10, 15, 0]
    assert avg_range(liste) == 20


def generate_saliency_figure(
    saliencies: dict,
    info,
    save_path: str = '',
    suffix: str = '',
    title: str = '',
    sensors: list = [''],
    sfreq=500,
    edge=100,
    cmap='coolwarm',
    stim_tick=None,
    show=False,
    outlines='head',
    topomap='window',
    signed=None,
    time_unit='ms',
    save_formats=('.png',),
):
    """
    Generates a figure visualizing saliency maps for MEG data.

    This function creates a grid of images showing the saliency maps for
    types of stimuli (e.g., image and sound) and sensor channels (e.g., MAG, GRAD1, GRAD2).
    It also plots a topomap for the maximum saliency index along with a color bar.

    Parameters
    ----------
    saliencies : dict
        Dictionary containing saliency maps. Keys should correspond to different types
        of stimuli (e.g., "image", "sound"), and values should be numpy arrays of shape
        3 x sensors x samples, representing the saliency maps for each channel.
    info : mne.Info or str
        MNE ``Info`` object for topographic plotting, or path to a directory containing
        ``camcan_info_{sensor_type}.npy`` files.
    save_path : str, optional
        Path to save the generated figure. Default is an empty string, which means the
        figure will not be saved automatically.
    suffix : str, optional
        Suffix to append to the filename when saving the figure. Default is an empty string.
    title : str, optional
        Title for the figure. Default is an empty string.
    sensors : list, optional
        List of sensor types to include in the visualization. Default is [""].
    sfreq : int, optional
        Sampling frequency for computation of xticks. Default is 500.
    edge : int, optional
        Edge margin in milliseconds trimmed from both ends of each epoch. Default is 100.
    cmap : str, optional
        Colormap to use for displaying the topo- and saliency maps. Default is "coolwarm".
    stim_tick : int, optional
        Tick position for the stimulus event in the time axis. Default is None.
    show : bool, optional
        Whether to show the figure or not. Useful for ipynb.
    outlines : str, optional
        Head outline style passed to ``mne.viz.plot_topomap``. Default is "head".
    topomap : str, optional
        Must be "window", "average" or "timing". If "average", the average saliency across time is used. If
        "timing", then the saliency at the highest saliency timing is used. If "window" is used,
        then the saliency window around the max saliency timing is used.

    Returns
    -------
    str
        File path to the saved figure.

    Notes
    -----
    The function assumes that the input saliency maps are normalized to have zero mean and
    unit variance. The colormap used for displaying the saliency maps is "coolwarm" by default,
    but can be changed with the `cmap` parameter.

    The function creates a grid layout with a subplot for each sensor channel and a subplot for the
    topomap. The grid layout is dynamically adjusted based on the number of sensors.

    The function does not handle exceptions that may occur during the plotting process, such as issues with
    file I/O or invalid input data.
    """

    assert topomap in ('timing', 'average', 'window'), (
        f"{topomap} is not a valid option for the topomap parameter. ('timing', 'average', 'window')"
    )
    assert time_unit in ('ms', 's'), f"{time_unit} is not a valid time_unit. ('ms', 's')"

    if signed is None:
        signed = any(np.nanmin(val) < 0 for val in saliencies.values())

    block_size = 3
    tick_ratio = 1000 / sfreq
    padding = int(edge / tick_ratio)
    if stim_tick is not None:
        assert stim_tick > edge, "Can't have stim_tick lower than the edge parameter."
    if suffix != '' and not suffix.endswith('_'):
        suffix += '_'
    n_blocs = len(sensors)  # number of blocs of figures in a line
    n_lines = len(saliencies)  # number of lines for the pyplot figure
    n_cols = n_blocs * block_size + 1  # number of columns for the pyplot figure
    grid = GridSpec(n_lines, n_cols, wspace=0.5)
    fig = plt.figure(figsize=(n_cols * 2, n_lines * 2))
    plt.title(title)
    plt.axis('off')
    axes = []
    # First pass to gather vlim values:
    for i, label in enumerate(saliencies.keys()):
        vlim = 0
        gradient = copy.copy(saliencies[label].squeeze())
        assert len(gradient) == n_blocs, (
            "Can't generate figures for all sensors, check if the saliencies have been properly computed."
        )
        max_abs = np.abs(gradient).max()
        if max_abs > 0:
            gradient = gradient / max_abs
        for j, sensor_type in zip(range(0, n_blocs * block_size, block_size), sensors):
            idx = j // block_size
            length = gradient[idx].shape[1]
            grads = copy.copy(gradient[idx])[:, padding : length - padding]
            vmax = grads.max()
            vmin = grads.min()
            vlim_curr = max(abs(vmax), abs(vmin))
            if vlim_curr > vlim:
                vlim = vlim_curr

        plot_vmin = -vlim if signed else 0.0
        plot_vmax = vlim
        cbar_ticks = (-vlim, 0, vlim) if signed else (0, vlim)

        for j, sensor_type in zip(range(0, n_blocs * block_size, block_size), sensors):
            idx = j // block_size
            length = gradient[idx].shape[1]
            grads = gradient[idx][:, padding : length - padding]

            segment_length = grads.shape[1]
            max_idx = np.unravel_index(abs(grads).argmax(), grads.shape)[1]
            axes.append(fig.add_subplot(grid[i, j : j + 2]))
            plt.imshow(grads, interpolation='nearest', aspect=1, vmin=plot_vmin, vmax=plot_vmax, cmap=cmap)
            axes[-1].spines['top'].set_visible(False)
            axes[-1].spines['right'].set_visible(False)
            axes[-1].yaxis.tick_right()

            x_ticks = [0, int(segment_length / 2), segment_length]

            if stim_tick is not None:
                stim_tick_index = int(stim_tick / tick_ratio) - padding
                x_ticks.append(stim_tick_index)
                plt.axvline(x=stim_tick_index, color='black', linestyle='--', linewidth=1)
            else:
                stim_tick_index = 0

            if topomap != 'average':
                plt.axvline(x=max_idx, color='red', linestyle='--', linewidth=1)
                if all(abs(x_tick - max_idx) > 10 for x_tick in x_ticks):
                    x_ticks.append(max_idx)

            x_ticks = sorted(set(x_ticks))
            if time_unit == 's':
                tick_labels = [round((x_tick - stim_tick_index) * tick_ratio / 1000, 3) for x_tick in x_ticks]
            else:
                tick_labels = [(x_tick - stim_tick_index) * tick_ratio for x_tick in x_ticks]

            plt.xticks(x_ticks, tick_labels, fontsize=8)
            axes[-1].set_yticks([])

            if j == 0:
                axes[-1].text(
                    -100, 50, label.capitalize(), ha='left', va='center', rotation='vertical', fontweight='bold'
                )
                plt.ylabel('sensors')
            if i == 0:
                plt.title(sensor_type)
            if i == n_lines - 1:
                plt.xlabel(f'time ({time_unit})')
            axes.append(fig.add_subplot(grid[i, j + 2]))
            if topomap == 'timing':
                data = grads[:, max_idx]
            elif topomap == 'window':
                start = max_idx - int(segment_length / 8)
                end = max_idx + int(segment_length / 8)
                if start < 0:
                    start = 0
                    end = min(segment_length, start + int(segment_length / 4))
                elif end > segment_length:
                    end = segment_length
                    start = max(0, end - int(segment_length / 4))
                data = grads[:, start:end].mean(axis=1)
            else:
                data = grads.mean(axis=1)

            if isinstance(info, str):
                linfo = np.load(
                    os.path.join(info, f'camcan_info_{sensor_type.lower()}.npy'), allow_pickle=True
                ).tolist()
            else:
                linfo = info
            topomap_kwargs = {
                'res': 300,
                'cmap': cmap,
                'vlim': (plot_vmin, plot_vmax),
                'show': False,
                'contours': 0,
                'axes': axes[-1],
                'sphere': 0.1,
            }
            if outlines is not None:
                topomap_kwargs['outlines'] = outlines
            im, _ = plot_topomap(data.ravel(), linfo, **topomap_kwargs)
            if topomap != 'average':
                timing_ms = (max_idx - stim_tick_index) * tick_ratio
                if time_unit == 's':
                    axes[-1].set_xlabel(f't = {timing_ms / 1000:.3f} s')
                else:
                    axes[-1].set_xlabel(f't = {timing_ms:.0f} ms')
            if idx == n_blocs - 1:
                axes.append(fig.add_subplot(grid[i, n_blocs * 3]))
                divider = make_axes_locatable(axes[-1])
                cax = divider.append_axes('left', size='17%', pad=0.05)
                fig.colorbar(im, cax=cax, ticks=cbar_ticks)
                axes[-1].axis('off')

    base_path = os.path.join(save_path, f'{suffix}saliencies')
    out_paths = []
    for ext in save_formats:
        ext = ext if ext.startswith('.') else f'.{ext}'
        p = f'{base_path}{ext}'
        plt.savefig(p, dpi=300, bbox_inches='tight')
        out_paths.append(p)
    if show:
        plt.show()
    plt.close()
    return out_paths[0] if out_paths else ''


def colorFader(c1, c2, mix=0, alpha=0.5):
    """Linearly interpolate between two matplotlib colors ``c1`` and ``c2``."""
    # fade (linear interpolate) from color c1 (at mix=0) to c2 (mix=1)
    c1 = np.array(mpl.colors.to_rgb(c1))
    c2 = np.array(mpl.colors.to_rgb(c2))
    return mpl.colors.to_hex((1 - mix) * c1 + mix * c2)


def plot_masked_epoch(data, mask, c1='white', c2='green', alpha=0.3, title: str = None):
    """
    Plot multi-channel epoch traces overlaid with a color-coded attribution mask.

    Parameters
    ----------
    data : np.ndarray
        2D array of shape ``(n_channels, n_samples)``.
    mask : np.ndarray
        2D mask array of the same shape as ``data``.
    c1 : str, optional
        Color corresponding to minimum mask values. Defaults to ``'white'``.
    c2 : str, optional
        Color corresponding to maximum mask values. Defaults to ``'green'``.
    alpha : float, optional
        Opacity of the mask overlay. Defaults to 0.3.
    title : str, optional
        Figure title. Defaults to None.

    Returns
    -------
    tuple
        ``(fig, axes)`` matplotlib figure and list of channel axes.
    """
    dim = len(data.shape)
    assert data.shape == mask.shape, 'Shape of the data should match shape of the mask.'
    assert dim == 2, f'Data is supposed to be a 2 dimension array, a {dim}-dimension array was given.'

    mask = (mask - mask.min()) / np.ptp(mask)
    fig, axes = plot_epoch(data, title)
    for i, ax in enumerate(axes):
        for j, x in enumerate(range(data.shape[1])):
            ax.axvline(x + 1, color=colorFader(c1, c2, mask[i, j]), zorder=0, alpha=alpha, linewidth=50)

    return fig, axes


def plot_epoch(data, title: str = None):
    """
    Plot stacked time-series traces for a single multi-channel epoch.

    Parameters
    ----------
    data : np.ndarray
        2D array of shape ``(n_channels, n_samples)``.
    title : str, optional
        Figure title. Defaults to None.

    Returns
    -------
    tuple
        ``(fig, axes)`` matplotlib figure and list of channel axes.
    """
    dim = len(data.shape)
    assert dim == 2, f'Data is supposed to be a 2 dimension array, a {dim}-dimension array was given.'

    grid = GridSpec(len(data), 1, hspace=0)
    fig = plt.figure(figsize=(10, 5))
    plt.suptitle(title, y=1.05)
    plt.axis('off')
    axes = []
    for i, chan in enumerate(data):
        ax = fig.add_subplot(grid[i, 0])
        plt.plot(chan, color='black', linewidth=1)
        plt.xlim(0, data.shape[1])
        ax.spines['top'].set_visible(False)
        ax.spines['right'].set_visible(False)
        # plt.ylabel(i, rotation="horizontal")
        ax.spines['left'].set_visible(False)
        ax.set_yticks([])
        if i != len(data) - 1:
            ax.spines['bottom'].set_visible(False)
            ax.set_xticks([])
        axes.append(ax)
    plt.tight_layout()

    # out_path = os.path.join(save_path, "visualizations", "average_trial.png")
    # plt.savefig(out_path, dpi=300)
    # return out_path
    return fig, axes


def _conv2d_dead_border(conv: torch.nn.Conv2d) -> tuple[int, int]:
    """Return per-side ``(dead_h, dead_w)`` outputs that depend strictly on zero-padding."""
    if conv.bias is not None:
        return (0, 0)
    kh, kw = conv.kernel_size if isinstance(conv.kernel_size, tuple) else (conv.kernel_size, conv.kernel_size)
    ph, pw = conv.padding if isinstance(conv.padding, tuple) else (conv.padding, conv.padding)
    sh, sw = conv.stride if isinstance(conv.stride, tuple) else (conv.stride, conv.stride)
    if not isinstance(ph, int) or not isinstance(pw, int):
        return (0, 0)
    dead_h = 0 if ph < kh else (ph - kh) // sh + 1
    dead_w = 0 if pw < kw else (pw - kw) // sw + 1
    return (dead_h, dead_w)


def _layer_dead_border(layer: torch.nn.Module) -> tuple[int, int]:
    """Compute per-side ``(dead_h, dead_w)`` strictly zero-padded borders for a conv module."""
    if isinstance(layer, torch.nn.Conv2d):
        return _conv2d_dead_border(layer)
    if isinstance(layer, DepthwiseConv2d):
        return _conv2d_dead_border(layer.depthwise)
    if isinstance(layer, SeparableConv2d):
        if layer.pointwise.bias is not None:
            return (0, 0)
        dh1, dw1 = _layer_dead_border(layer.depthwise)
        dh2, dw2 = _conv2d_dead_border(layer.pointwise)
        pw = layer.pointwise
        kh, kw = pw.kernel_size if isinstance(pw.kernel_size, tuple) else (pw.kernel_size, pw.kernel_size)
        sh, sw = pw.stride if isinstance(pw.stride, tuple) else (pw.stride, pw.stride)
        total_h = (dh1 // sh if kh == 1 else 0) + dh2
        total_w = (dw1 // sw if kw == 1 else 0) + dw2
        return (total_h, total_w)
    return (0, 0)


def get_active_crop_transform(target_layers):
    """
    Build a ``reshape_transform`` that strips strictly zero-padded outer borders
    from a target convolutional layer's activations and gradients.

    Parameters
    ----------
    target_layers : list of nn.Module
        Target convolutional layer(s) passed to a CAM extractor.

    Returns
    -------
    callable or None
        Transform cropping dead zero-padded rows/columns, or ``None`` if none exist.
    """
    if len(target_layers) != 1:
        return None
    dead_h, dead_w = _layer_dead_border(target_layers[0])
    if dead_h == 0 and dead_w == 0:
        return None

    def _crop(tensor: torch.Tensor) -> torch.Tensor:
        h_slice = slice(dead_h, -dead_h) if dead_h > 0 else slice(None)
        w_slice = slice(dead_w, -dead_w) if dead_w > 0 else slice(None)
        return tensor[:, :, h_slice, w_slice]

    return _crop


def _resolve_cam_class(method):
    """Resolve a CAM method name or class to a ``pytorch_grad_cam`` class."""
    if isinstance(method, type):
        return method
    cam_classes = {'hirescam': HiResCAM, 'gradcam': GradCAM}
    key = str(method).lower().replace('-', '').replace('_', '')
    if key not in cam_classes:
        raise ValueError(f"Unsupported CAM method '{method}'. Expected one of {tuple(cam_classes)} or a CAM class.")
    return cam_classes[key]


def _make_temporal_cam_class(cam_cls):
    """Wrap a CAM class to collapse the spatial axis equally into a 1D temporal profile."""

    class _TemporalCAM(cam_cls):
        def compute_cam_per_layer(self, input_tensor, targets, eigen_smooth):
            if self.detach:
                activations_list = [a.cpu().data.numpy() for a in self.activations_and_grads.activations]
                grads_list = [g.cpu().data.numpy() for g in self.activations_and_grads.gradients]
            else:
                activations_list = list(self.activations_and_grads.activations)
                grads_list = list(self.activations_and_grads.gradients)

            target_width = input_tensor.shape[-1]
            cam_per_target_layer = []
            for i, target_layer in enumerate(self.target_layers):
                layer_activations = activations_list[i] if i < len(activations_list) else None
                layer_grads = grads_list[i] if i < len(grads_list) else None
                cam = self.get_cam_image(
                    input_tensor, target_layer, targets, layer_activations, layer_grads, eigen_smooth
                )
                cam = np.maximum(cam, 0)
                # Average across remaining spatial rows equally before temporal upsampling
                cam_1d = cam.mean(axis=1, keepdims=True)
                scaled = scale_cam_image(cam_1d, (target_width, 1))
                cam_per_target_layer.append(scaled[:, None, :])
            return cam_per_target_layer

    return _TemporalCAM


def compute_cams(
    net,
    target_layers,
    dataset,
    verbose=3,
    method='HiResCAM',
    reshape_transform=None,
    crop_zero_padding=True,
    temporal_only=False,
):
    """
    Compute subject-averaged CAM maps for high-confidence predictions across a dataset.

    Defaults to ``HiResCAM``, which preserves per-sensor spatial weighting when targeting
    pre-spatial-mixing layers (e.g., ``EEGNet.feature_extraction[0]``). For post-spatial-mixing
    layers (e.g., ``EEGNet.feature_extraction[7]``), pass ``method='GradCAM'`` and
    ``temporal_only=True`` to extract 1D timing-only curves without spatial distortion.

    Parameters
    ----------
    net : nn.Module
        Trained PyTorch neural network.
    target_layers : list of nn.Module
        Convolutional layer(s) to target for CAM extraction.
    dataset : EpochedDataset
        Preloaded (but not yet data-loaded) dataset containing subject metadata.
    verbose : int, optional
        Logging verbosity level. Defaults to 3.
    method : str or type, optional
        CAM method name (``'HiResCAM'`` or ``'GradCAM'``) or ``pytorch_grad_cam`` class.
        Defaults to ``'HiResCAM'``.
    reshape_transform : callable, optional
        Optional transform applied to activations and gradients before CAM computation.
        When ``None`` and ``crop_zero_padding=True``, strictly zero-padded borders of the
        target layer are cropped automatically.
    crop_zero_padding : bool, optional
        Whether to automatically strip strictly zero-padded outer borders from the target
        layer when ``reshape_transform`` is ``None``. Defaults to True.
    temporal_only : bool, optional
        If True, collapse the spatial axis equally into a 1D temporal profile of length ``T``
        per trial (returning ``(n_subjects, T)`` per class). Defaults to False.

    Returns
    -------
    list of np.ndarray
        Per-class arrays of subject-averaged CAM maps: shape ``(n_subjects, C, T)`` when
        ``temporal_only=False`` or ``(n_subjects, T)`` when ``temporal_only=True``.
    """
    assert len(dataset.subject_list) != 0, (
        'No subject in the dataset, please use dataset.preload before using this function.'
    )
    assert len(dataset.data) == 0, 'Do not load the dataset before using this function.'

    cam_cls = _resolve_cam_class(method)
    if temporal_only:
        cam_cls = _make_temporal_cam_class(cam_cls)

    if reshape_transform is None and crop_zero_padding:
        reshape_transform = get_active_crop_transform(target_layers)

    try:
        device = next(net.parameters()).device
    except StopIteration:
        device = torch.device(cuda_check())

    n_classes = len(dataset.target_labels) if dataset.target_labels else 2
    all_cams = [[] for _ in range(n_classes)]

    # CAM requires inference mode: dropout off and BatchNorm using running stats.
    was_training = net.training
    net.eval()

    for sub in dataset.subject_list:
        sub_dataset = copy.deepcopy(dataset)
        if verbose > 2:
            print(f'Processing subject {sub}')
        try:
            sub_dataset.load(dataset.data_path, one_sub=sub, verbose=verbose)
        except Exception as e:
            if verbose > 0:
                print(f'Skipping subject {sub}: {e}')
            continue
        if len(sub_dataset) == 0:
            continue

        if len(all_cams) < len(sub_dataset.target_labels):
            all_cams.extend([] for _ in range(len(sub_dataset.target_labels) - len(all_cams)))

        for i, _ in enumerate(sub_dataset.target_labels):
            input_tensor = sub_dataset.data[sub_dataset.targets == i]
            if len(input_tensor) == 0:
                continue

            # Check model confidence
            with torch.no_grad():
                outputs = net(input_tensor.float().to(device))  # Forward pass
                probabilities = F.softmax(outputs, dim=1)
                confidences = probabilities[:, i].cpu()  # Confidence for class `i`
            high_conf_indices = confidences > 0.9  # Filter high-confidence predictions

            if high_conf_indices.sum() > 0:  # Only proceed if there are high-confidence predictions
                high_conf_input_tensor = input_tensor[high_conf_indices].float().to(device)
                targets = [ClassifierOutputTarget(i)] * len(high_conf_input_tensor)

                # Compute CAM only for high-confidence samples
                with cam_cls(
                    model=net, target_layers=target_layers, reshape_transform=reshape_transform
                ) as cam_extractor:
                    grayscale_cam = cam_extractor(input_tensor=high_conf_input_tensor, targets=targets)
                if temporal_only:
                    grayscale_cam = grayscale_cam.squeeze(axis=1)
                valid_cams = [cam for cam in grayscale_cam if not np.isnan(cam).any() and cam.max() > 0]

                if len(valid_cams) > 0:
                    average_cam = np.mean(valid_cams, axis=0)
                    all_cams[i].append(average_cam)

    net.train(was_training)

    return [np.array(label_cams) for label_cams in all_cams]


def compute_input_x_gradient(
    net, dataset, verbose=3, mode='abs', collapse_sensor_types=True, normalize=True, threshold=0.9
):
    """
    Compute subject-averaged Input x Gradient attribution maps for high-confidence predictions.

    Unlike CAM methods, Input x Gradient operates directly in input sensor x time space
    (``x * d(y_c)/dx``), so it works identically for architectures whose first layer mixes
    all sensors (e.g., ``MEEGNet``, ``VarCNN``, ``LfCNN``) as well as ``EEGNet``.

    Parameters
    ----------
    net : nn.Module
        Trained PyTorch neural network.
    dataset : EpochedDataset
        Preloaded (but not yet data-loaded) dataset containing subject metadata.
    verbose : int, optional
        Logging verbosity level. Defaults to 3.
    mode : {'abs', 'positive', 'signed'}, optional
        How to transform raw ``input * grad`` before aggregation:
        - ``'abs'``: magnitude ``|x * grad|`` (default).
        - ``'positive'``: ``ReLU(x * grad)`` (strictly class-supporting evidence).
        - ``'signed'``: raw signed ``x * grad``.
    collapse_sensor_types : bool, optional
        If True, average across sensor types (axis 1, e.g., MAG/GRAD1/GRAD2) to produce
        ``(n_subjects, C, T)`` per class. If False, return ``(n_subjects, S, C, T)``.
        Defaults to True.
    normalize : bool, optional
        Whether to normalize each trial map by its peak magnitude before averaging within a
        subject. Defaults to True.
    threshold : float, optional
        Minimum softmax confidence for class ``i`` required to include a trial. Defaults to 0.9.

    Returns
    -------
    list of np.ndarray
        Per-class arrays of subject-averaged Input x Gradient attribution maps.
    """
    if mode not in ('abs', 'positive', 'signed'):
        raise ValueError(f"Unsupported mode '{mode}'. Expected one of ('abs', 'positive', 'signed').")
    assert len(dataset.subject_list) != 0, (
        'No subject in the dataset, please use dataset.preload before using this function.'
    )
    assert len(dataset.data) == 0, 'Do not load the dataset before using this function.'

    try:
        device = next(net.parameters()).device
    except StopIteration:
        device = torch.device(cuda_check())

    n_classes = len(dataset.target_labels) if dataset.target_labels else 2
    all_attrs = [[] for _ in range(n_classes)]

    was_training = net.training
    net.eval()

    for sub in dataset.subject_list:
        sub_dataset = copy.deepcopy(dataset)
        if verbose > 2:
            print(f'Processing subject {sub}')
        try:
            sub_dataset.load(dataset.data_path, one_sub=sub, verbose=verbose)
        except Exception as e:
            if verbose > 0:
                print(f'Skipping subject {sub}: {e}')
            continue
        if len(sub_dataset) == 0:
            continue

        if len(all_attrs) < len(sub_dataset.target_labels):
            all_attrs.extend([] for _ in range(len(sub_dataset.target_labels) - len(all_attrs)))

        for i, _ in enumerate(sub_dataset.target_labels):
            input_tensor = sub_dataset.data[sub_dataset.targets == i]
            if len(input_tensor) == 0:
                continue

            with torch.no_grad():
                outputs = net(input_tensor.float().to(device))
                probabilities = F.softmax(outputs, dim=1)
                confidences = probabilities[:, i].cpu()
            high_conf_indices = confidences > threshold

            if high_conf_indices.sum() > 0:
                x = input_tensor[high_conf_indices].float().to(device).detach().requires_grad_(True)
                net.zero_grad()
                logits = net(x)
                logits[:, i].sum().backward()
                ixg = (x * x.grad).detach().cpu().numpy()

                if mode == 'abs':
                    attr = np.abs(ixg)
                elif mode == 'positive':
                    attr = np.maximum(ixg, 0.0)
                else:
                    attr = ixg

                if collapse_sensor_types:
                    attr = attr.mean(axis=1)

                if normalize:
                    reduce_axes = tuple(range(1, attr.ndim))
                    denom = np.abs(attr).max(axis=reduce_axes, keepdims=True)
                    attr = np.where(denom > 0, attr / np.where(denom > 0, denom, 1.0), 0.0)

                valid = [a for a in attr if not np.isnan(a).any() and np.abs(a).max() > 0]
                if len(valid) > 0:
                    all_attrs[i].append(np.mean(valid, axis=0))

    net.train(was_training)

    return [np.array(label_attrs) for label_attrs in all_attrs]


def plot_cam(input_tensor, cams, name, label, out_path='.', colorbar=True, cmap='viridis', method='HiResCAM'):
    """
    Overlay averaged CAM activation maps on an input sample and save the figure.

    Parameters
    ----------
    input_tensor : torch.Tensor or np.ndarray
        Example input tensor with shape ``(N, S, C, T)``.
    cams : np.ndarray
        Array of CAM maps to average along axis 0.
    name : str
        Model or experiment name prefix for saved image filenames.
    label : str
        Class label name included in the plot title and output filename.
    out_path : str, optional
        Output directory for saved PNG files. Defaults to ``'.'``.
    colorbar : bool, optional
        Whether to include a colorbar next to the heatmap. Defaults to True.
    cmap : str, optional
        Matplotlib colormap name. Defaults to ``'viridis'``.
    method : str, optional
        CAM method label used in plot title and output filenames. Defaults to ``'HiResCAM'``.

    Returns
    -------
    matplotlib.figure.Figure
        Generated matplotlib figure.
    """
    cam_output_path = os.path.join(out_path, f'{name}_{label}_{method}.png')

    grayscale_cam = cams.mean(axis=0)
    grayscale_cam = (grayscale_cam - grayscale_cam.min()) / (grayscale_cam.max() - grayscale_cam.min())
    img = np.moveaxis(np.array(input_tensor[0]), 0, 2)
    img = np.array([img[:, :, 0]] * 3)
    img = np.moveaxis(img, 0, 2)
    cam_image = show_cam_on_image(img, grayscale_cam, use_rgb=True)
    cam_image = cv2.cvtColor(cam_image, cv2.COLOR_RGB2BGR)

    if os.path.exists(cam_output_path):
        os.remove(cam_output_path)
    cv2.imwrite(cam_output_path, cam_image)

    # Plot with colorbar and axis labels
    fig, ax = plt.subplots()
    ax.imshow(img, aspect='auto')  # Show the original image
    im = ax.imshow(grayscale_cam, cmap=cmap, alpha=0.7)  # Overlay heatmap
    ax.set_title(f'{name}_{method}_{label}')
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Sensors')
    ax.set_xticks([0, 75, 150, 225, 300, 375])  # Set x-axis ticks
    ax.set_xticklabels([-0.15, 0, 0.15, 0.3, 0.45, 0.6])
    ax.set_yticks([])  # Remove y-axis ticks

    if colorbar:
        divider = make_axes_locatable(ax)
        cax = divider.append_axes('right', size='5%', pad=0.15)
        cbar = plt.colorbar(im, cax=cax)
        cbar.set_ticks([0, 0.5, 1])
        cbar.set_ticklabels([0, 0.5, 1])

    plt.savefig(os.path.join(out_path, f'{name}_{label}_{method}_with_colorbar.png'))
    plt.show()
    return fig


def plot_temporal_cam(
    temporal_cams,
    labels,
    sfreq=500,
    stim_tick=75,
    name='',
    out_path=None,
    title='Grad-CAM Temporal Importance',
    show=True,
):
    """
    Plot 1D subject-averaged temporal CAM curves (mean +/- SEM) across classes.

    Intended for post-spatial-mixing layers (such as ``EEGNet.feature_extraction[7]``)
    whose feature maps retain temporal structure but no genuine sensor-level localization.

    Parameters
    ----------
    temporal_cams : list of np.ndarray
        Per-class arrays of shape ``(n_subjects, T)`` returned by
        ``compute_cams(..., temporal_only=True)``.
    labels : list of str
        Class display names matching ``temporal_cams``.
    sfreq : int or float, optional
        Sampling frequency in Hz. Defaults to 500.
    stim_tick : int, optional
        Sample index of stimulus onset (``t = 0 s``). Defaults to 75.
    name : str, optional
        Model prefix for saved figure filename. Defaults to ``''``.
    out_path : str, optional
        Directory in which to save the figure. If ``None``, the figure is not saved.
    title : str, optional
        Plot title. Defaults to ``'Layer-7 Grad-CAM Temporal Importance'``.
    show : bool, optional
        Whether to call ``plt.show()``. Defaults to True.

    Returns
    -------
    matplotlib.figure.Figure
        Generated matplotlib figure.
    """
    fig, ax = plt.subplots(figsize=(8, 3.5), layout='constrained')
    for label, cams in zip(labels, temporal_cams):
        if len(cams) == 0:
            continue
        cams = np.asarray(cams)
        if cams.ndim == 3:
            cams = cams.mean(axis=1)
        times = (np.arange(cams.shape[-1]) - stim_tick) / sfreq
        mean_curve = cams.mean(axis=0)
        sem_curve = cams.std(axis=0, ddof=1) / np.sqrt(len(cams)) if len(cams) > 1 else np.zeros_like(mean_curve)
        peak_idx = int(np.argmax(mean_curve))
        peak_time = times[peak_idx]
        (line,) = ax.plot(times, mean_curve, linewidth=2, label=f'{label} (peak {peak_time:.3f} s)')
        ax.fill_between(times, mean_curve - sem_curve, mean_curve + sem_curve, color=line.get_color(), alpha=0.2)
        ax.axvline(peak_time, color=line.get_color(), linestyle=':', linewidth=1.2, alpha=0.8)

    ax.axvline(0.0, color='black', linestyle='--', linewidth=1, label='Stimulus onset')
    ax.set_xlabel('Time (s)')
    ax.set_ylabel('Mean normalized Grad-CAM')
    ax.set_title(title)
    ax.spines['top'].set_visible(False)
    ax.spines['right'].set_visible(False)
    ax.legend(frameon=False)

    if out_path is not None:
        prefix = f'{name}_' if name else ''
        fig.savefig(os.path.join(out_path, f'{prefix}temporal_GradCAM.png'), dpi=300, bbox_inches='tight')
    if show:
        plt.show()
    return fig


def find_spatial_conv_layer(net: torch.nn.Module) -> tuple[int, torch.nn.Module]:
    """
    Locate the spatial-filtering convolutional layer inside ``net.feature_extraction``.

    Identifies the first convolutional module (``Conv2d`` or ``DepthwiseConv2d``) whose
    kernel spans the sensor axis (``kh == n_channels`` or ``kh > 1 and kw == 1``).

    Parameters
    ----------
    net : nn.Module
        Neural network exposing ``feature_extraction`` and ``input_size``.

    Returns
    -------
    tuple of (int, nn.Module)
        ``(layer_idx, layer)`` for the spatial-filtering layer.

    Raises
    ------
    ValueError
        If no spatial-filtering convolutional layer is found.
    """
    n_channels = net.input_size[1] if hasattr(net, 'input_size') else None
    for idx, layer in enumerate(net.feature_extraction):
        conv = layer.depthwise if isinstance(layer, DepthwiseConv2d) else layer
        if isinstance(conv, torch.nn.Conv2d):
            kh, kw = conv.kernel_size if isinstance(conv.kernel_size, tuple) else (conv.kernel_size, conv.kernel_size)
            if (n_channels is not None and kh == n_channels and kw == 1) or (kh > 1 and kw == 1):
                return idx, layer
    raise ValueError(f'No spatial convolutional layer found in {type(net).__name__}.feature_extraction.')


def find_last_feature_layer(net: torch.nn.Module, post_activation: bool = True) -> tuple[int, torch.nn.Module]:
    """
    Locate the final convolutional feature layer in ``net.feature_extraction``.

    Parameters
    ----------
    net : nn.Module
        Neural network exposing ``feature_extraction``.
    post_activation : bool, optional
        If True, advance past immediately following normalization, pooling, and
        activation layers so activations reflect the post-nonlinearity representation
        fed downstream (e.g., ``MEEGNet.feature_extraction[10]`` or
        ``EEGNet.feature_extraction[9]``). If False, return the last convolutional
        module itself. Defaults to True.

    Returns
    -------
    tuple of (int, nn.Module)
        ``(layer_idx, layer)`` for the target layer.

    Raises
    ------
    ValueError
        If no convolutional layer is found in ``net.feature_extraction``.
    """
    conv_types = (torch.nn.Conv2d, DepthwiseConv2d, SeparableConv2d)
    last_conv_idx = None
    for idx, layer in enumerate(net.feature_extraction):
        if isinstance(layer, conv_types):
            last_conv_idx = idx
    if last_conv_idx is None:
        raise ValueError(f'No convolutional layer found in {type(net).__name__}.feature_extraction.')

    if not post_activation:
        return last_conv_idx, net.feature_extraction[last_conv_idx]

    activation_types = (torch.nn.ReLU, torch.nn.ELU, torch.nn.GELU, torch.nn.LeakyReLU, torch.nn.Tanh, torch.nn.Sigmoid)
    passthrough_types = (torch.nn.BatchNorm2d, torch.nn.MaxPool2d, torch.nn.AvgPool2d)
    target_idx = last_conv_idx
    for idx in range(last_conv_idx + 1, len(net.feature_extraction)):
        layer = net.feature_extraction[idx]
        if isinstance(layer, activation_types):
            target_idx = idx
            break
        if isinstance(layer, passthrough_types):
            target_idx = idx
            continue
        break
    return target_idx, net.feature_extraction[target_idx]


def _step_temporal_rf(layer: torch.nn.Module, cur_len: int, center0: float, jump: float, rf_len: int):
    """Update 1D temporal receptive-field state across a single module."""
    if isinstance(layer, DepthwiseConv2d):
        return _step_temporal_rf(layer.depthwise, cur_len, center0, jump, rf_len)
    if isinstance(layer, SeparableConv2d):
        cur_len, center0, jump, rf_len = _step_temporal_rf(layer.depthwise, cur_len, center0, jump, rf_len)
        return _step_temporal_rf(layer.pointwise, cur_len, center0, jump, rf_len)

    if isinstance(layer, (torch.nn.Conv2d, torch.nn.MaxPool2d, torch.nn.AvgPool2d)):
        kw = layer.kernel_size[1] if isinstance(layer.kernel_size, tuple) else layer.kernel_size
        stride = layer.stride if layer.stride is not None else layer.kernel_size
        sw = stride[1] if isinstance(stride, tuple) else stride
        pw = layer.padding[1] if isinstance(layer.padding, tuple) else layer.padding
        dilation = getattr(layer, 'dilation', 1)
        dw = dilation[1] if isinstance(dilation, tuple) else dilation
        if not isinstance(pw, int):
            raise TypeError(f'Non-integer padding {pw!r} is not supported for receptive-field calculation.')
        eff_kw = dw * (kw - 1) + 1
        out_len = (cur_len + 2 * pw - eff_kw) // sw + 1
        center0 = center0 + ((eff_kw - 1) / 2.0 - pw) * jump
        rf_len = rf_len + (eff_kw - 1) * jump
        jump = jump * sw
        return out_len, center0, jump, rf_len

    return cur_len, center0, jump, rf_len


def compute_temporal_rf_times(layers, n_samples: int, sfreq: float = 500, stim_tick: int = 75) -> np.ndarray:
    """
    Compute exact receptive-field-centered timestamps (in seconds) for a sequence of layers.

    Tracks valid-convolution shrinkage, padding, pooling, and striding along the time axis
    so feature-map activations align with input-signal time rather than being stretched
    across ``n_samples``.

    Parameters
    ----------
    layers : iterable of nn.Module
        Ordered sequence of modules from input up to and including the hooked layer
        (e.g., ``list(net.feature_extraction)[:layer_id + 1]``).
    n_samples : int
        Number of input time samples ``T``.
    sfreq : float, optional
        Sampling frequency in Hz. Defaults to 500.
    stim_tick : int, optional
        Input sample index corresponding to ``t = 0 s`` (stimulus onset). Defaults to 75.

    Returns
    -------
    np.ndarray
        1D array of receptive-field center times in seconds for each output time bin.
    """
    cur_len = int(n_samples)
    center0 = 0.0
    jump = 1.0
    rf_len = 1
    for layer in layers:
        cur_len, center0, jump, rf_len = _step_temporal_rf(layer, cur_len, center0, jump, rf_len)
    centers = center0 + np.arange(cur_len, dtype=np.float64) * jump
    return (centers - stim_tick) / float(sfreq)


def _haufe_from_cov(x_mat: np.ndarray, w_mat: np.ndarray, reg: float = 1e-6) -> np.ndarray:
    """Compute Haufe forward patterns ``A = Cov(X) @ W @ inv(Cov(S))`` from centered ``(D, M)`` data."""
    n_samples = x_mat.shape[1]
    if n_samples < 2:
        raise ValueError('At least 2 time samples are required to estimate covariance for Haufe patterns.')
    x_centered = x_mat - x_mat.mean(axis=1, keepdims=True)
    cov_x = (x_centered @ x_centered.T) / float(n_samples - 1)
    s_mat = w_mat.T @ x_centered
    cov_s = (s_mat @ s_mat.T) / float(n_samples - 1)
    k = cov_s.shape[0]
    scale = np.trace(cov_s) / float(max(k, 1))
    cov_s_reg = cov_s + reg * (scale if scale > 0 else 1.0) * np.eye(k, dtype=np.float64)
    try:
        inv_cov_s = np.linalg.inv(cov_s_reg)
    except np.linalg.LinAlgError:
        inv_cov_s = np.linalg.pinv(cov_s_reg)
    return cov_x @ w_mat @ inv_cov_s


def compute_haufe_patterns(
    net: torch.nn.Module, data, layer_idx: int | None = None, joint_sensors: bool = True, reg: float = 1e-6
) -> np.ndarray:
    """
    Compute Haufe et al. (2014) forward spatial activation patterns ``A = Cov(X) W Cov(S)^{-1}``.

    Transforms backward spatial filter weights ``W`` into interpretable forward topographic
    patterns ``A`` that reflect how underlying neural sources project onto MEG/EEG sensors,
    accounting for sensor covariance and correlated-noise cancellation.

    Supports both full spatial-mixing layers (e.g., ``MEEGNet``, ``VarCNN``, ``LfCNN``
    where layer 0 is ``Conv2d(S, K, (C, 1))``) and depthwise spatial layers (e.g., ``EEGNet``
    ``feature_extraction[2]`` ``DepthwiseConv2d``).

    Parameters
    ----------
    net : nn.Module
        Trained neural network exposing ``feature_extraction``.
    data : torch.Tensor or np.ndarray
        Input epochs of shape ``(N, S, C, T)`` used to estimate the input covariance ``Cov(X)``.
    layer_idx : int, optional
        Index of the spatial convolutional layer in ``net.feature_extraction``. If ``None``,
        located automatically via :func:`find_spatial_conv_layer`.
    joint_sensors : bool, optional
        For full spatial conv layers mixing all ``S`` sensor types simultaneously, whether to
        compute the joint ``(S * C) x (S * C)`` covariance across all sensor types (recommended,
        mathematically exact for ``MEEGNet``) or separate ``C x C`` covariances per sensor type.
        Defaults to True.
    reg : float, optional
        Relative Tikhonov regularization factor added to ``Cov(S)`` before inversion for
        numerical stability. Defaults to ``1e-6``.

    Returns
    -------
    np.ndarray
        Forward activation patterns of shape ``(n_filters, n_sensor_types, n_channels)``
        (e.g., ``(100, 3, 102)`` for ``MEEGNet``, ``(32, 1, 102)`` for ``EEGNet``).
    """
    if layer_idx is None:
        layer_idx, layer = find_spatial_conv_layer(net)
    else:
        layer = net.feature_extraction[layer_idx]

    conv = layer.depthwise if isinstance(layer, DepthwiseConv2d) else layer
    if not isinstance(conv, torch.nn.Conv2d):
        raise TypeError(f'Layer {layer_idx} ({type(layer).__name__}) is not a supported spatial conv layer.')

    try:
        device = next(net.parameters()).device
    except StopIteration:
        device = torch.device('cpu')

    x_tensor = torch.as_tensor(data, dtype=torch.float32, device=device)
    if x_tensor.ndim != 4:
        raise ValueError(f'Expected 4D input data (N, S, C, T), got shape {tuple(x_tensor.shape)}.')

    was_training = net.training
    net.eval()
    with torch.no_grad():
        x_in = x_tensor
        for prev_layer in list(net.feature_extraction)[:layer_idx]:
            x_in = prev_layer(x_in)
    net.train(was_training)

    x_np = x_in.detach().cpu().numpy().astype(np.float64)
    w_np = conv.weight.detach().cpu().numpy().astype(np.float64)
    k_out, _, kh, kw = w_np.shape
    if kw != 1:
        raise ValueError(f'Expected spatial kernel width 1, got kernel shape {(kh, kw)}.')

    # Crop symmetric dead zero-padding along the sensor axis if upstream temporal conv padded H
    h_in = x_np.shape[2]
    if h_in > kh:
        trim = (h_in - kh) // 2
        x_np = x_np[:, :, trim : trim + kh, :]
    elif h_in < kh:
        raise ValueError(f'Spatial input height {h_in} is smaller than kernel height {kh}.')

    n_trials, n_in_ch, n_chan, n_time = x_np.shape

    if conv.groups == 1:
        # Full spatial mixing across all input channels/sensor types: W has shape (K, S, C, 1)
        if joint_sensors:
            x_mat = x_np.transpose(1, 2, 0, 3).reshape(n_in_ch * n_chan, n_trials * n_time)
            w_mat = w_np.squeeze(-1).reshape(k_out, n_in_ch * n_chan).T
            a_mat = _haufe_from_cov(x_mat, w_mat, reg=reg)
            return a_mat.T.reshape(k_out, n_in_ch, n_chan)

        patterns = np.zeros((k_out, n_in_ch, n_chan), dtype=np.float64)
        for s in range(n_in_ch):
            x_s = x_np[:, s, :, :].transpose(1, 0, 2).reshape(n_chan, n_trials * n_time)
            w_s = w_np[:, s, :, 0].T
            a_s = _haufe_from_cov(x_s, w_s, reg=reg)
            patterns[:, s, :] = a_s.T
        return patterns

    # Depthwise / grouped spatial conv (e.g., EEGNet): each group g has D spatial filters
    if n_in_ch % conv.groups != 0 or k_out % conv.groups != 0:
        raise ValueError(f'Incompatible groups={conv.groups} for in_channels={n_in_ch}, out_channels={k_out}.')
    in_per_group = n_in_ch // conv.groups
    out_per_group = k_out // conv.groups
    patterns = np.zeros((k_out, in_per_group, n_chan), dtype=np.float64)
    for g in range(conv.groups):
        in_slice = slice(g * in_per_group, (g + 1) * in_per_group)
        out_slice = slice(g * out_per_group, (g + 1) * out_per_group)
        x_g = x_np[:, in_slice, :, :].transpose(1, 2, 0, 3).reshape(in_per_group * n_chan, n_trials * n_time)
        w_g = w_np[out_slice, :, :, 0].reshape(out_per_group, in_per_group * n_chan).T
        a_g = _haufe_from_cov(x_g, w_g, reg=reg)
        patterns[out_slice] = a_g.T.reshape(out_per_group, in_per_group, n_chan)
    return patterns
