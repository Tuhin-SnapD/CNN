"""
Core layer implementations for the NumPy-based CNN.
"""

from __future__ import annotations

from typing import Literal

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view


Array = np.ndarray


def _adam_update(
    param: Array,
    grad: Array,
    m: Array,
    v: Array,
    step_num: int,
    learning_rate: float,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
) -> None:
    """Apply an in-place Adam parameter update."""
    m[:] = beta1 * m + (1.0 - beta1) * grad
    v[:] = beta2 * v + (1.0 - beta2) * (grad * grad)
    m_hat = m / (1.0 - beta1**step_num)
    v_hat = v / (1.0 - beta2**step_num)
    param -= learning_rate * m_hat / (np.sqrt(v_hat) + eps)


class Linear:
    def __init__(
        self,
        in_features: int,
        out_features: int,
        learning_rate: float,
        regularisation: Literal["l1", "l2", "elastic", None] = None,
        reg_strength: tuple[float, float] | None = None,
    ) -> None:
        limit = np.sqrt(6.0 / (in_features + out_features))
        self.weights = np.random.uniform(-limit, limit, (out_features, in_features))
        self.bias = np.zeros(out_features)
        self.learning_rate = learning_rate
        self.regularisation = regularisation
        self.reg_strength = reg_strength or (0.0, 0.0)
        self._cache_inputs: Array | None = None
        self._cache_grad: Array | None = None
        self._t = 0
        self._m_w = np.zeros_like(self.weights)
        self._v_w = np.zeros_like(self.weights)
        self._m_b = np.zeros_like(self.bias)
        self._v_b = np.zeros_like(self.bias)

    def forward(self, x: Array) -> Array:
        self._cache_inputs = x
        return x @ self.weights.T + self.bias

    def backward(self, grad_output: Array) -> Array:
        if self._cache_inputs is None:
            raise RuntimeError("Linear.backward called before forward.")
        self._cache_grad = grad_output
        grad_input = grad_output @ self.weights
        return grad_input

    def step(self) -> None:
        if self._cache_inputs is None or self._cache_grad is None:
            raise RuntimeError("Linear.step called before forward/backward.")
        grad_w = self._cache_grad.T @ self._cache_inputs / self._cache_inputs.shape[0]
        grad_b = np.mean(self._cache_grad, axis=0)

        if self.regularisation == "l2":
            grad_w += self.reg_strength[1] * self.weights
        elif self.regularisation == "l1":
            grad_w += self.reg_strength[0] * np.sign(self.weights)
        elif self.regularisation == "elastic":
            grad_w += (
                self.reg_strength[0] * np.sign(self.weights)
                + self.reg_strength[1] * self.weights
            )

        self._t += 1
        _adam_update(self.weights, grad_w, self._m_w, self._v_w, self._t, self.learning_rate)
        _adam_update(self.bias, grad_b, self._m_b, self._v_b, self._t, self.learning_rate)


class Flatten:
    def __init__(self) -> None:
        self._from_shape: tuple[int, ...] | None = None

    def forward(self, x: Array) -> Array:
        self._from_shape = x.shape[1:]
        return x.reshape(x.shape[0], -1)

    def backward(self, grad_output: Array) -> Array:
        if self._from_shape is None:
            raise RuntimeError("Flatten.backward called before forward.")
        return grad_output.reshape((grad_output.shape[0],) + self._from_shape)

    def step(self) -> None:
        """Flatten has no trainable parameters."""


class MaxPool2d:
    """2D max-pooling layer over (N, C, H, W) feature maps."""

    def __init__(self, pool_size: int = 2, stride: int | None = None) -> None:
        self.pool_size = pool_size
        self.stride = stride or pool_size
        self._cache_input_shape: tuple[int, ...] | None = None
        self._cache_argmax: Array | None = None

    def output_dim(self, input_dim: int) -> int:
        return ((input_dim - self.pool_size) // self.stride) + 1

    def forward(self, x: Array) -> Array:
        b, c, h, w = x.shape
        out_h = ((h - self.pool_size) // self.stride) + 1
        out_w = ((w - self.pool_size) // self.stride) + 1
        windows = sliding_window_view(x, (self.pool_size, self.pool_size), axis=(2, 3))
        windows = windows[:, :, :: self.stride, :: self.stride, :, :][:, :, :out_h, :out_w, :, :]
        flat = windows.reshape(b, c, out_h, out_w, -1)
        argmax = np.argmax(flat, axis=-1)
        self._cache_input_shape = x.shape
        self._cache_argmax = argmax
        return np.take_along_axis(flat, argmax[..., None], axis=-1).squeeze(-1)

    def backward(self, grad_output: Array) -> Array:
        if self._cache_input_shape is None or self._cache_argmax is None:
            raise RuntimeError("MaxPool2d.backward called before forward.")
        b, c, h, w = self._cache_input_shape
        _, _, out_h, out_w = grad_output.shape
        grad_input = np.zeros((b, c, h, w), dtype=grad_output.dtype)
        for kh in range(self.pool_size):
            h_end = kh + out_h * self.stride
            for kw in range(self.pool_size):
                w_end = kw + out_w * self.stride
                mask = self._cache_argmax == (kh * self.pool_size + kw)
                grad_input[:, :, kh : h_end : self.stride, kw : w_end : self.stride] += (
                    grad_output * mask
                )
        return grad_input

    def step(self) -> None:
        """MaxPool2d has no trainable parameters."""


class Convolution:
    def __init__(
        self,
        filter_size: int,
        num_filters: int,
        in_channels: int,
        input_dim: int,
        dilation: int = 1,
        learning_rate: float = 0.002,
        stride: int = 1,
        padding: int = 0,
    ) -> None:
        self.filter_size = filter_size
        self.num_filters = num_filters
        self.in_channels = in_channels
        self.dilation = dilation
        self.learning_rate = learning_rate
        self.stride = stride
        self.padding = padding
        std = np.sqrt(2.0 / (in_channels * filter_size * filter_size))
        self.filters = np.random.normal(
            0.0, std, (num_filters, in_channels, filter_size, filter_size)
        )
        self.bias = np.zeros(num_filters)
        self._input_dim = input_dim
        self.feature_map_dim = int(
            ((input_dim + 2 * padding - self.effective_filter_size) / stride) + 1
        )
        self._cache_input_shape: tuple[int, ...] | None = None
        self._cache_cols: Array | None = None
        self._cache_grad: Array | None = None
        self._cache_grad_bias: Array | None = None
        self._t = 0
        self._m_f = np.zeros_like(self.filters)
        self._v_f = np.zeros_like(self.filters)
        self._m_b = np.zeros_like(self.bias)
        self._v_b = np.zeros_like(self.bias)

    @property
    def effective_filter_size(self) -> int:
        return self.filter_size + (self.filter_size - 1) * (self.dilation - 1)

    def _pad(self, x: Array) -> Array:
        if self.padding == 0:
            return x
        return np.pad(
            x,
            ((0, 0), (0, 0), (self.padding, self.padding), (self.padding, self.padding)),
            mode="constant",
        )

    def forward(self, x: Array) -> Array:
        padded = self._pad(x)
        b = padded.shape[0]
        eff = self.effective_filter_size
        out_dim = self.feature_map_dim
        windows = sliding_window_view(padded, (eff, eff), axis=(2, 3))
        windows = windows[
            :, :, :: self.stride, :: self.stride, :: self.dilation, :: self.dilation
        ][:, :, :out_dim, :out_dim, :, :]
        cols = windows.transpose(0, 2, 3, 1, 4, 5).reshape(
            b * out_dim * out_dim, self.in_channels * self.filter_size * self.filter_size
        )
        w_flat = self.filters.reshape(self.num_filters, -1)
        out = (cols @ w_flat.T + self.bias).reshape(b, out_dim, out_dim, self.num_filters)
        self._cache_input_shape = padded.shape
        self._cache_cols = cols
        return out.transpose(0, 3, 1, 2)

    def backward(self, grad_output: Array) -> Array:
        if self._cache_input_shape is None or self._cache_cols is None:
            raise RuntimeError("Convolution.backward called before forward.")

        batch_size = grad_output.shape[0]
        out_dim = self.feature_map_dim
        dout = grad_output.transpose(0, 2, 3, 1).reshape(
            batch_size * out_dim * out_dim, self.num_filters
        )
        self._cache_grad = (dout.T @ self._cache_cols).reshape(self.filters.shape) / batch_size
        self._cache_grad_bias = np.sum(dout, axis=0) / batch_size

        w_flat = self.filters.reshape(self.num_filters, -1)
        grad_windows = (dout @ w_flat).reshape(
            batch_size, out_dim, out_dim, self.in_channels, self.filter_size, self.filter_size
        ).transpose(0, 3, 1, 2, 4, 5)
        gradient_input = np.zeros(self._cache_input_shape, dtype=grad_output.dtype)
        for k in range(self.filter_size):
            h_start = k * self.dilation
            h_end = h_start + out_dim * self.stride
            for l in range(self.filter_size):
                w_start = l * self.dilation
                w_end = w_start + out_dim * self.stride
                gradient_input[
                    :, :, h_start : h_end : self.stride, w_start : w_end : self.stride
                ] += grad_windows[:, :, :, :, k, l]

        if self.padding == 0:
            return gradient_input
        return gradient_input[
            :,
            :,
            self.padding : gradient_input.shape[2] - self.padding,
            self.padding : gradient_input.shape[3] - self.padding,
        ]

    def step(self) -> None:
        if self._cache_grad is None or self._cache_grad_bias is None:
            raise RuntimeError("Convolution.step called before backward.")
        self._t += 1
        _adam_update(self.filters, self._cache_grad, self._m_f, self._v_f, self._t, self.learning_rate)
        _adam_update(self.bias, self._cache_grad_bias, self._m_b, self._v_b, self._t, self.learning_rate)

