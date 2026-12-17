import torch
import torch.nn as nn
import torch.nn.functional as F


class Conv2dWithConstraint(nn.Conv2d):
    """
    2D convolutional layer with a max-norm constraint on its filter weights.

    Parameters
    ----------
    *args
        Positional arguments forwarded to ``torch.nn.Conv2d``.
    max_norm : float, optional
        Maximum L2 norm allowed for each filter weight vector. Defaults to 1.
    **kwargs
        Keyword arguments forwarded to ``torch.nn.Conv2d``.
    """

    def __init__(self, *args, max_norm=1, **kwargs):
        self.max_norm = max_norm
        super(Conv2dWithConstraint, self).__init__(*args, **kwargs)

    def forward(self, x):
        """Renormalize filter weights to ``max_norm`` and apply 2D convolution."""
        with torch.no_grad():
            self.weight.data = torch.renorm(self.weight.data, p=2, dim=0, maxnorm=self.max_norm)
        return super(Conv2dWithConstraint, self).forward(x)


class DeMixing(nn.Module):
    """
    Spatial demixing Layer.

    Parameters
    ----------
    size : int
        Number of output features.
    nonlin : callable, optional
        Activation function.
    axis : int, optional
        Axis to apply demixing.
    regularize : str, optional
        Regularization type (``'l1_lambda'`` or ``'l2_scope'``). Defaults to ``'l1_lambda'``.
    bias_trainable : bool, optional
        Whether the bias parameter is trainable. Defaults to True.
    bias_const : float, optional
        Initial constant value for the bias parameter. Defaults to 0.
    unitnorm : bool, optional
        Whether to normalize the demixed output to unit L2 norm. Defaults to False.
    """

    def __init__(
        self,
        size,
        nonlin=nn.Identity(),
        axis=-1,
        regularize='l1_lambda',
        bias_trainable=True,
        bias_const=0,
        unitnorm=False,
    ):
        super(DeMixing, self).__init__()
        self.size = size
        self.nonlin = nonlin
        self.axis = axis
        self.bias_trainable = bias_trainable
        self.bias_const = bias_const

        self.w = nn.Parameter(torch.empty((size,)), requires_grad=True)
        self.b_in = nn.Parameter(torch.empty((size,)), requires_grad=self.bias_trainable)

        nn.init.kaiming_uniform_(self.w, nonlinearity='relu')
        nn.init.constant_(self.b_in, self.bias_const)

        self.constraint = nn.functional.normalize if unitnorm else None

        self.reg = None
        if regularize == 'l1_lambda':
            self.reg = nn.L1Loss()
        elif regularize == 'l2_scope':
            self.reg = nn.MSELoss()

    def forward(self, x):
        """
        Apply demixing to the input tensor.

        Parameters
        ----------
        x : torch.Tensor
            Input tensor.

        Returns
        -------
        torch.Tensor
            Demixed tensor.
        """
        demix = torch.tensordot(x, self.w, dims=([self.axis], [0]))
        demix = self.nonlin(demix + self.b_in)
        if self.constraint:
            demix = self.constraint(demix, p=2, dim=1)
        return demix


class Flatten(nn.Module):
    """
    Flatten layer to connect feature extraction and classification parts of a network.
    """

    def forward(self, x):
        """Flattens the input tensor."""
        return x.view(x.size(0), -1)


class DepthwiseConv2d(nn.Module):
    """
    Depthwise separable convolutional layer.

    Parameters
    ----------
    in_channels : int
        Number of input channels.
    kernel_size : int or tuple
        Size of the convolutional kernel.
    depthwise_multiplier : int, optional
        Multiplier for depthwise convolution. Defaults to 1.
    **kwargs
        Additional keyword arguments forwarded to ``torch.nn.Conv2d``.

    Attributes
    ----------
    depthwise : nn.Conv2d
        Depthwise convolutional layer.
    """

    def __init__(self, in_channels, kernel_size, depthwise_multiplier=1, **kwargs):
        super(DepthwiseConv2d, self).__init__()
        self.depthwise = nn.Conv2d(
            in_channels, in_channels * depthwise_multiplier, kernel_size, groups=in_channels, **kwargs
        )

    def forward(self, x):
        """Applies depthwise convolution to the input tensor."""
        return self.depthwise(x)


class SeparableConv2d(nn.Module):
    """
    Separable convolutional layer (depthwise + pointwise convolution).

    Parameters
    ----------
    in_channels : int
        Number of input channels.
    out_channels : int
        Number of output channels.
    kernel_size : int or tuple
        Size of the convolutional kernel.
    **kwargs
        Additional keyword arguments forwarded to the convolution layers.

    Attributes
    ----------
    depthwise : DepthwiseConv2d
        Depthwise convolutional layer.
    pointwise : nn.Conv2d
        Pointwise convolutional layer.
    """

    def __init__(self, in_channels, out_channels, kernel_size, **kwargs):
        super(SeparableConv2d, self).__init__()
        self.depthwise = DepthwiseConv2d(in_channels, kernel_size, **kwargs)
        self.pointwise = nn.Conv2d(in_channels, out_channels, kernel_size=1, **kwargs)

    def forward(self, x):
        """Applies separable convolution to the input tensor."""
        return self.pointwise(self.depthwise(x))
