"""Small NumPy-backed tensor library with first-order reverse-mode autograd.

    from wtgrad import Tensor, FTensor as F

    x = Tensor([[1., 2.]])
    w = Tensor.randn(3, 2, seed=0, requires_grad=True)
    loss = F.cross_entropy(F.linear(x, w), [2])
    loss.backward()
    print(w.grad)
"""

from __future__ import annotations

from contextlib import contextmanager
from contextvars import ContextVar
from enum import Enum, auto
from math import prod

import numpy as np


class UnaryOps(Enum):
    NEG = auto()
    RELU = auto()
    LOG = auto()
    EXP = auto()
    SQRT = auto()
    SIGMOID = auto()


class BinaryOps(Enum):
    ADD = auto()
    SUB = auto()
    MUL = auto()
    DIV = auto()
    CMPLT = auto()
    MAX = auto()


class ReduceOps(Enum):
    SUM = auto()
    MAX = auto()


def _sigmoid(x):
    if x.dtype.kind != "f":
        x = x.astype(np.float64)
    return np.exp(-np.logaddexp(0, -x))


_UNARY = {
    UnaryOps.NEG: np.negative,
    UnaryOps.RELU: lambda x: np.maximum(x, 0),
    UnaryOps.LOG: np.log,
    UnaryOps.EXP: np.exp,
    UnaryOps.SQRT: np.sqrt,
    UnaryOps.SIGMOID: _sigmoid,
}
_BINARY = {
    BinaryOps.ADD: np.add,
    BinaryOps.SUB: np.subtract,
    BinaryOps.MUL: np.multiply,
    BinaryOps.DIV: np.true_divide,
    BinaryOps.CMPLT: np.less,
    BinaryOps.MAX: np.maximum,
}
_REDUCE = {ReduceOps.SUM: np.sum, ReduceOps.MAX: np.max}


def _dims(*values):
    if len(values) == 1 and isinstance(values[0], (tuple, list)):
        values = values[0]
    if any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) for v in values):
        raise TypeError("Dimensions must be integers")
    return tuple(map(int, values))


def _axes(ndim, dim=None, axis=None):
    if axis is not None:
        if dim is not None:
            raise TypeError("Specify either dim or axis")
        dim = axis
    if dim is None:
        return tuple(range(ndim))
    dims = _dims(dim)
    if ndim == 0 and dims in ((0,), (-1,)):
        return ()
    if any(d < -ndim or d >= ndim for d in dims):
        raise IndexError(f"Invalid dimensions {dims} for rank {ndim}")
    axes = tuple(d % ndim for d in dims)
    if len(set(axes)) != len(axes):
        raise ValueError(f"Repeated dimensions {dims}")
    return axes


class LazyBuffer:
    """Eager CPU storage. Operations return new buffers and may share NumPy views."""

    __array_priority__ = 1000

    def __init__(self, data, *, dtype=None):
        if isinstance(data, LazyBuffer):
            data = data._np
        if not isinstance(data, (np.ndarray, np.generic, list, tuple, int, float)):
            raise TypeError(f"Expected real numeric data, got {type(data).__name__}")
        array = np.asarray(data)
        if array.dtype.kind not in "buif":
            raise TypeError(f"Unsupported data type {array.dtype}")
        if dtype is not None:
            if np.dtype(dtype).kind not in "buif":
                raise TypeError(f"Unsupported dtype {dtype}")
            array = array.astype(dtype, copy=False)
        self._np = array

    @property
    def shape(self):
        return self._np.shape

    @property
    def dtype(self):
        return self._np.dtype

    def numpy(self):
        return self._np.copy()

    def __repr__(self):
        return f"LazyBuffer({self._np!r})"

    @classmethod
    def const(cls, value, shape, dtype=np.float32):
        if not isinstance(value, (int, float, np.integer, np.floating, np.bool_)):
            raise TypeError("Fill value must be a real scalar")
        return cls(np.full(_dims(shape), value, dtype=dtype))

    @classmethod
    def rand(cls, shape, seed=None, dtype=np.float32):
        rng = np.random.default_rng(seed)
        if np.dtype(dtype) == np.float16:
            # Draw 11 random bits so rounding never produces the upper endpoint 1.
            bits = rng.integers(0, 2048, size=_dims(shape), dtype=np.uint16)
            return cls(bits.astype(np.float16) / 2048)
        return cls(rng.random(_dims(shape), dtype=dtype))

    def e(self, op: UnaryOps | BinaryOps, other=None) -> LazyBuffer:
        """Apply one elementwise operation, with NumPy broadcasting for binary ops."""
        if isinstance(op, UnaryOps):
            if other is not None:
                raise TypeError(f"{op.name} takes no second operand")
            return LazyBuffer(_UNARY[op](self._np))
        if not isinstance(op, BinaryOps):
            raise TypeError("Expected UnaryOps or BinaryOps")
        if other is None:
            raise TypeError(f"{op.name} requires a second operand")
        if isinstance(other, LazyBuffer):
            other = other._np
        elif not isinstance(other, (float, int)):
            other = LazyBuffer(other)._np
        return LazyBuffer(_BINARY[op](self._np, other))

    def r(self, op: ReduceOps, axis=None, keepdim=True):
        if not isinstance(op, ReduceOps):
            raise TypeError("Expected ReduceOps")
        axes = _axes(self._np.ndim, axis)
        return LazyBuffer(_REDUCE[op](self._np, axis=axes, keepdims=keepdim))

    def reshape(self, *shape):
        return LazyBuffer(self._np.reshape(_dims(*shape)))

    def expand(self, *shape):
        shape = _dims(*shape)
        offset = len(shape) - len(self.shape)
        target = tuple(self.shape[i - offset] if d == -1 and i >= offset else d
                       for i, d in enumerate(shape))
        return LazyBuffer(np.broadcast_to(self._np, target))

    def permute(self, *order):
        return LazyBuffer(self._np.transpose(_dims(*order)))

    def sum_to(self, shape):
        """Undo broadcasting by summing added and stretched dimensions."""
        if self.shape == shape:
            return self
        if np.broadcast_shapes(self.shape, shape) != self.shape:
            raise ValueError(f"Cannot reduce gradient {self.shape} to {shape}")
        padded = (1,) * (len(self.shape) - len(shape)) + shape
        axes = tuple(i for i, size in enumerate(padded) if size == 1)
        return self.r(ReduceOps.SUM, axes).reshape(shape)

    def __neg__(self):
        return self.e(UnaryOps.NEG)

    def add(self, other):
        return self.e(BinaryOps.ADD, other)

    def sub(self, other):
        return self.e(BinaryOps.SUB, other)

    def mul(self, other):
        return self.e(BinaryOps.MUL, other)

    def div(self, other):
        return self.e(BinaryOps.DIV, other)

    def matmul(self, other):
        if not isinstance(other, LazyBuffer):
            other = LazyBuffer(other)
        return LazyBuffer(np.matmul(self._np, other._np))

    __add__ = __radd__ = add
    __sub__ = sub
    __mul__ = __rmul__ = mul
    __truediv__ = div
    __matmul__ = matmul

    def __rsub__(self, other):
        if isinstance(other, (int, float)):
            return LazyBuffer(np.subtract(other, self._np))
        return LazyBuffer(other) - self

    def __rtruediv__(self, other):
        if isinstance(other, (int, float)):
            return LazyBuffer(np.divide(other, self._np))
        return LazyBuffer(other) / self

    def __rmatmul__(self, other):
        return LazyBuffer(other) @ self


_grad_enabled = ContextVar("grad_enabled", default=True)


class Function:
    """A fresh context per call. Subclasses work exclusively on buffers."""

    def __init__(self, *tensors):
        self.parents = tensors
        self.needs_input_grad = tuple(t.requires_grad for t in tensors)
        self.requires_grad = _grad_enabled.get() and any(self.needs_input_grad)

    @classmethod
    def apply(cls, *tensors, **kwargs) -> Tensor:
        if not all(isinstance(t, Tensor) for t in tensors):
            raise TypeError(f"{cls.__name__}.apply expects Tensor operands")
        ctx = cls(*tensors)
        result = ctx.forward(*(t.data for t in tensors), **kwargs)
        if not isinstance(result, LazyBuffer):
            raise TypeError("forward must return a LazyBuffer")
        out = Tensor(result, requires_grad=ctx.requires_grad)
        if ctx.requires_grad:
            out._ctx = ctx
        return out

    def forward(self, *buffers, **kwargs):
        raise NotImplementedError

    def backward(self, grad):
        raise NotImplementedError


class Cast(Function):
    """Floating-point conversion. backward() restores each parent's dtype."""

    def forward(self, x, dtype):
        return LazyBuffer(x, dtype=dtype)

    def backward(self, grad):
        return grad


class Neg(Function):
    def forward(self, x):
        return -x

    def backward(self, grad):
        return -grad


class Relu(Function):
    def forward(self, x):
        self.x = x
        return x.e(UnaryOps.RELU)

    def backward(self, grad):
        return grad * (self.x._np > 0)


class Log(Function):
    def forward(self, x):
        self.x = x
        return x.e(UnaryOps.LOG)

    def backward(self, grad):
        return grad / self.x


class Exp(Function):
    def forward(self, x):
        self.out = x.e(UnaryOps.EXP)
        return self.out

    def backward(self, grad):
        return grad * self.out


class Sqrt(Function):
    def forward(self, x):
        self.out = x.e(UnaryOps.SQRT)
        return self.out

    def backward(self, grad):
        return grad / (self.out * 2)


class Sigmoid(Function):
    def forward(self, x):
        self.out = x.e(UnaryOps.SIGMOID)
        return self.out

    def backward(self, grad):
        return grad * self.out * (1 - self.out)


class Add(Function):
    def forward(self, x, y):
        return x + y

    def backward(self, grad):
        return grad, grad


class Sub(Function):
    def forward(self, x, y):
        return x - y

    def backward(self, grad):
        return grad, -grad


class Mul(Function):
    def forward(self, x, y):
        self.x, self.y = x, y
        return x * y

    def backward(self, grad):
        dx, dy = self.needs_input_grad
        return grad * self.y if dx else None, grad * self.x if dy else None


class Div(Function):
    def forward(self, x, y):
        self.y = y
        self.out = x / y
        return self.out

    def backward(self, grad):
        scaled = grad / self.y
        return scaled, -scaled * self.out if self.needs_input_grad[1] else None


class Sum(Function):
    def forward(self, x, axis, keepdim=True):
        self.shape = x.shape
        self.axes = _axes(len(x.shape), axis)
        self.keepdim = keepdim
        return x.r(ReduceOps.SUM, self.axes, keepdim)

    def backward(self, grad):
        if not self.keepdim:
            grad = LazyBuffer(np.expand_dims(grad._np, self.axes))
        return grad.expand(self.shape)


class Max(Function):
    def forward(self, x, axis, keepdim=True):
        self.axes = _axes(len(x.shape), axis)
        self.keepdim = keepdim
        self.x = x
        self.out = x.r(ReduceOps.MAX, self.axes, keepdim)
        return self.out

    def backward(self, grad):
        values = self.out._np
        if not self.keepdim:
            values = np.expand_dims(values, self.axes)
            grad = LazyBuffer(np.expand_dims(grad._np, self.axes))
        mask = self.x._np == values
        # Split the gradient evenly between tied maxima.
        return grad * mask / mask.sum(axis=self.axes, keepdims=True)


class Reshape(Function):
    def forward(self, x, shape):
        self.shape = x.shape
        return x.reshape(shape)

    def backward(self, grad):
        return grad.reshape(self.shape)


class Expand(Function):
    def forward(self, x, shape):
        self.shape = x.shape
        return x.expand(shape)

    def backward(self, grad):
        return grad.sum_to(self.shape)


class Permute(Function):
    def forward(self, x, order):
        order = _axes(len(x.shape), order)
        self.inverse = tuple(np.argsort(order))
        return x.permute(order)

    def backward(self, grad):
        return grad.permute(self.inverse)


class MatMul(Function):
    """Matrix product on the last two axes, with broadcast batch dimensions."""

    def forward(self, x, y):
        self.x, self.y = x, y
        return x @ y

    def backward(self, grad):
        dx, dy = self.needs_input_grad
        return (grad @ self.y._np.swapaxes(-2, -1) if dx else None,
                LazyBuffer(self.x._np.swapaxes(-2, -1)) @ grad if dy else None)


class SelectClasses(Function):
    """Select one log-probability per row without allocating one-hot labels."""

    def forward(self, x, labels):
        self.shape = x.shape
        self.index = np.arange(x.shape[0]), labels
        return LazyBuffer(x._np[self.index])

    def backward(self, grad):
        result = np.zeros(self.shape, dtype=grad.dtype)
        result[self.index] = grad._np
        return LazyBuffer(result)


class Tensor:
    """A real-valued tensor. Gradients accumulate on leaves until zero_grad().

    Python floats default to float32. NumPy inputs retain their dtype. Integer
    inputs with requires_grad=True are promoted to float32 unless dtype is set.
    """

    __array_priority__ = 1100

    def __init__(self, data, requires_grad=False, *, dtype=None):
        if not isinstance(requires_grad, bool):
            raise TypeError("requires_grad must be a bool")
        if isinstance(data, Tensor):
            data = data.data
        if isinstance(data, LazyBuffer):
            buffer = data if dtype is None else LazyBuffer(data, dtype=dtype)
        else:
            buffer = LazyBuffer(data, dtype=dtype)
            if dtype is None and type(data) in (float, list, tuple) and buffer.dtype.kind == "f":
                buffer = LazyBuffer(buffer, dtype=np.float32)
            elif isinstance(data, np.ndarray) and np.shares_memory(buffer._np, data):
                buffer = LazyBuffer(buffer.numpy())
        if requires_grad and buffer.dtype.kind != "f":
            if dtype is not None or buffer.dtype.kind == "b":
                raise TypeError("Gradients require a floating-point dtype")
            buffer = LazyBuffer(buffer, dtype=np.float32)
        self._data = buffer
        self.requires_grad = requires_grad
        self.grad: Tensor | None = None
        self._ctx: Function | None = None

    @property
    def data(self):
        return self._data

    @property
    def shape(self):
        return self.data.shape

    @property
    def ndim(self):
        return len(self.shape)

    @property
    def dtype(self):
        return self.data.dtype

    def __repr__(self):
        return f"Tensor({self.data._np!r}, requires_grad={self.requires_grad})"

    def numpy(self):
        return self.data.numpy()

    def item(self):
        return self.data._np.item()

    def detach(self):
        return Tensor(self.data)

    @classmethod
    def full(cls, shape, value, *, dtype=np.float32, requires_grad=False):
        return cls(LazyBuffer.const(value, shape, dtype), requires_grad, dtype=dtype)

    @classmethod
    def zeros(cls, *shape, **kwargs):
        return cls.full(_dims(*shape), 0, **kwargs)

    @classmethod
    def ones(cls, *shape, **kwargs):
        return cls.full(_dims(*shape), 1, **kwargs)

    @classmethod
    def rand(cls, *shape, seed=None, dtype=np.float32, requires_grad=False):
        return cls(LazyBuffer.rand(_dims(*shape), seed, dtype), requires_grad)

    @classmethod
    def randn(cls, *shape, seed=None, dtype=np.float32, requires_grad=False):
        # Keep the original Box-Muller sequence for reproducible seeded models.
        work_dtype = np.float32 if np.dtype(dtype) == np.float16 else dtype
        u, v = LazyBuffer.rand((2, *_dims(*shape)), seed, work_dtype)._np
        samples = np.sqrt(-2.0 * np.log(1.0 - u)) * np.cos(2.0 * np.pi * v)
        return cls(LazyBuffer(samples, dtype=dtype), requires_grad)

    @staticmethod
    @contextmanager
    def no_grad():
        token = _grad_enabled.set(False)
        try:
            yield
        finally:
            _grad_enabled.reset(token)

    def zero_grad(self):
        self.grad = None

    def assign(self, value):
        """Replace a leaf's storage without recording an optimizer step."""
        if self._ctx is not None:
            raise RuntimeError("Only leaf tensors can be updated")
        if isinstance(value, Tensor):
            value = value.data
        buffer = Tensor(value, dtype=self.dtype).data
        if buffer.shape != self.shape:
            raise ValueError(f"Expected shape {self.shape}, got {buffer.shape}")
        self._data = buffer
        return self

    def _topological_order(self):
        # Iterative postorder keeps deeply chained expressions off Python's stack.
        order, seen = [], set()
        stack = [(self, False)]
        while stack:
            node, visited = stack.pop()
            if visited:
                order.append(node)
            elif node not in seen:
                seen.add(node)
                stack.append((node, True))
                if node._ctx is not None:
                    stack.extend((p, False) for p in node._ctx.parents if p.requires_grad)
        return order

    def backward(self, gradient=None):
        """Backpropagate a vector-Jacobian product. A scalar defaults to seed 1."""
        if not self.requires_grad:
            raise RuntimeError("This tensor does not require gradients")
        if gradient is None:
            if prod(self.shape) != 1:
                raise ValueError("Non-scalar outputs need an explicit gradient")
            seed = LazyBuffer.const(1, self.shape, self.dtype)
        else:
            if isinstance(gradient, Tensor):
                gradient = gradient.data
            seed = Tensor(gradient, dtype=self.dtype).data
            if seed.shape != self.shape:
                raise ValueError(f"Expected gradient shape {self.shape}, got {seed.shape}")

        # Only leaf gradients persist between calls. Shared paths add within a pass.
        pending = {self: seed}
        for node in reversed(self._topological_order()):
            grad = pending.pop(node, None)
            if grad is None:
                continue
            if node._ctx is None:
                if node.grad is not None:
                    grad = node.grad.data + grad
                node.grad = Tensor(grad)
                continue
            grads = node._ctx.backward(grad)
            if not isinstance(grads, (list, tuple)):
                grads = (grads,)
            for parent, part in zip(node._ctx.parents, grads, strict=True):
                if not parent.requires_grad or part is None:
                    continue
                if not isinstance(part, LazyBuffer):
                    raise TypeError("backward must return buffers or None")
                part = LazyBuffer(part.sum_to(parent.shape), dtype=parent.dtype)
                pending[parent] = pending[parent] + part if parent in pending else part

    def _operand(self, other):
        if isinstance(other, Tensor):
            return other
        if isinstance(other, (float, int)) and self.dtype.kind == "f":
            return Tensor(other, dtype=self.dtype)
        return Tensor(other)

    def neg(self):
        return Neg.apply(self)

    def relu(self):
        return Relu.apply(self)

    def log(self):
        return Log.apply(self)

    def exp(self):
        return Exp.apply(self)

    def sqrt(self):
        return Sqrt.apply(self)

    def sigmoid(self):
        return Sigmoid.apply(self)

    def add(self, other):
        return Add.apply(self, self._operand(other))

    def sub(self, other):
        return Sub.apply(self, self._operand(other))

    def mul(self, other):
        return Mul.apply(self, self._operand(other))

    def div(self, other):
        return Div.apply(self, self._operand(other))

    def matmul(self, other):
        other = self._operand(other)
        if not self.ndim or not other.ndim:
            raise ValueError("matmul requires at least one dimension per operand")
        # Promote vectors to matrices so MatMul.backward has a single rule.
        x = self.reshape(1, -1) if self.ndim == 1 else self
        y = other.reshape(-1, 1) if other.ndim == 1 else other
        out = MatMul.apply(x, y)
        if self.ndim == 1 or other.ndim == 1:
            shape = list(out.shape)
            if self.ndim == 1:
                shape.pop(-2)
            if other.ndim == 1:
                shape.pop()
            return out.reshape(shape)
        return out

    __neg__ = neg
    __add__ = __radd__ = add
    __sub__ = sub
    __mul__ = __rmul__ = mul
    __truediv__ = div
    __matmul__ = matmul

    def __rsub__(self, other):
        return self._operand(other).sub(self)

    def __rtruediv__(self, other):
        return self._operand(other).div(self)

    def __rmatmul__(self, other):
        return self._operand(other).matmul(self)

    def reshape(self, *shape):
        return Reshape.apply(self, shape=_dims(*shape))

    def expand(self, *shape):
        return Expand.apply(self, shape=_dims(*shape))

    def permute(self, *order):
        return Permute.apply(self, order=_dims(*order))

    def transpose(self, dim0=-2, dim1=-1):
        order = list(range(self.ndim))
        a, b = _dims(dim0, dim1)
        order[a], order[b] = order[b], order[a]
        return self.permute(order)

    @property
    def T(self):
        return self.permute(*reversed(range(self.ndim)))

    def sum(self, dim=None, keepdim=False, *, axis=None):
        return Sum.apply(self, axis=_axes(self.ndim, dim, axis), keepdim=keepdim)

    def max(self, dim=None, keepdim=False, *, axis=None):
        return Max.apply(self, axis=_axes(self.ndim, dim, axis), keepdim=keepdim)

    def mean(self, dim=None, keepdim=False, *, axis=None):
        axes = _axes(self.ndim, dim, axis)
        # A count larger than 65504 cannot even be represented in float16.
        count = prod(self.shape[d] for d in axes)
        if self.dtype == np.float16:
            total = Cast.apply(self, dtype=np.float32).sum(axes, keepdim)
            return Cast.apply(total / count, dtype=self.dtype)
        return self.sum(axes, keepdim) / count

    def softmax(self, dim=None, *, axis=None):
        return FTensor.softmax(self, dim, axis=axis)

    def log_softmax(self, dim=None, *, axis=None):
        return FTensor.log_softmax(self, dim, axis=axis)


class FTensor:
    """Functional neural network operations. Use 'from wtgrad import FTensor as F'."""

    @staticmethod
    def linear(x: Tensor, weight: Tensor, bias: Tensor | None = None) -> Tensor:
        """Apply x @ weight.T + bias, with weight shaped (out_features, in_features)."""
        if not isinstance(x, Tensor) or not isinstance(weight, Tensor):
            raise TypeError("linear expects Tensor inputs and weights")
        if weight.ndim != 2 or x.ndim == 0 or x.shape[-1] != weight.shape[1]:
            raise ValueError(f"Incompatible input {x.shape} and weight {weight.shape}")
        if bias is not None:
            if not isinstance(bias, Tensor):
                raise TypeError("bias must be a Tensor")
            if bias.shape != (weight.shape[0],):
                raise ValueError("bias must have shape (out_features,)")
        out = x @ weight.T
        return out if bias is None else out + bias

    @staticmethod
    def relu(x: Tensor):
        return Relu.apply(x)

    @staticmethod
    def sigmoid(x: Tensor):
        return Sigmoid.apply(x)

    @staticmethod
    def _shift(x, dim, axis):
        if not isinstance(x, Tensor):
            raise TypeError("Expected a Tensor")
        if dim is None and axis is None:
            dim = -1
        axes = _axes(x.ndim, dim, axis)
        # Shift in floating point to avoid unsigned wrap and narrow integer overflow.
        if x.dtype.kind != "f":
            x = Cast.apply(x, dtype=np.float64)
        elif x.dtype == np.float16:
            x = Cast.apply(x, dtype=np.float32)
        return x - x.max(axes, keepdim=True), axes

    @staticmethod
    def softmax(x: Tensor, dim=None, *, axis=None):
        shifted, dim = FTensor._shift(x, dim, axis)
        weights = shifted.exp()
        probs = weights / weights.sum(dim, keepdim=True)
        return Cast.apply(probs, dtype=x.dtype) if x.dtype == np.float16 else probs

    @staticmethod
    def log_softmax(x: Tensor, dim=None, *, axis=None):
        shifted, dim = FTensor._shift(x, dim, axis)
        logs = shifted - shifted.exp().sum(dim, keepdim=True).log()
        return Cast.apply(logs, dtype=x.dtype) if x.dtype == np.float16 else logs

    @staticmethod
    def cross_entropy(logits: Tensor, labels, reduction="mean"):
        """Cross entropy for (N, C) logits and (N,) integer class indices."""
        if not isinstance(logits, Tensor):
            raise TypeError("logits must be a Tensor")
        if logits.ndim != 2 or not all(logits.shape):
            raise ValueError("Expected non-empty (N, C) logits")
        labels = labels.numpy() if isinstance(labels, Tensor) else np.array(labels)
        if labels.dtype.kind not in "iu":
            raise TypeError("Class indices must be integers")
        if labels.shape != (logits.shape[0],):
            raise ValueError("Expected one label per row")
        if np.any(labels < 0) or np.any(labels >= logits.shape[1]):
            raise ValueError("Class index out of range")
        # A correct loss can exceed the range of its half-precision inputs.
        if logits.dtype == np.float16:
            logits = Cast.apply(logits, dtype=np.float32)
        log_probs = FTensor.log_softmax(logits)
        losses = -SelectClasses.apply(log_probs, labels=labels)
        if reduction == "none":
            return losses
        if reduction == "sum":
            return losses.sum()
        if reduction == "mean":
            return losses.mean()
        raise ValueError("reduction must be 'none', 'sum' or 'mean'")

    sparse_categorical_cross_entropy = cross_entropy


F = FTensor
