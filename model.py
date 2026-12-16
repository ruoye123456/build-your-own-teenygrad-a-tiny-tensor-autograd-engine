"""
Build Your Own teenygrad: A Tiny Tensor Autograd Engine

Assembled from your step-by-step solutions.
"""

import numpy as np

# Step 1 - prod
import numpy as np
def prod(shape):
    # TODO: Multiply together the elements of a shape tuple to get the total number of elements.
    if not shape:
        return 1
    shape = np.array(shape)
    return np.prod(shape)

# Step 2 - argsort
import numpy as np
def argsort(values):
    # TODO: Return the indices that would sort values in ascending order.
    return np.argsort(values).tolist()

# Step 3 - make_op_enums
from enum import Enum, auto
def make_op_enums():
    # TODO: create four enum classes naming every supported operation kind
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
    class MovementOps(Enum):
        RESHAPE = auto()
        EXPAND = auto()
        PERMUTE = auto()
    return UnaryOps, BinaryOps, ReduceOps, MovementOps

# Step 4 - LazyBuffer
import numpy as np
class LazyBuffer:
    def __init__(self, np_array):
        # TODO: wrap np_array as an ndarray and expose shape and dtype
        self._np = np.array(np_array)
        self.shape = self._np.shape
        self.dtype = self._np.dtype

# Step 5 - lazybuffer_const
import numpy as np
def const(value, shape):
    # TODO: Create a new LazyBuffer of the given shape filled with a constant value.
    return LazyBuffer(np.full(shape, value, dtype=np.float32))
LazyBuffer.const = staticmethod(const)

# Step 6 - rand
import numpy as np
def rand(shape, seed=None):
    # TODO: return a LazyBuffer of uniform random floats in [0, 1) with given shape
    rng = np.random.default_rng(seed=seed)
    x = rng.random(shape,dtype=np.float32)
    return LazyBuffer(x)

# Step 7 - lazybuffer_unary_e
def e(self, op):
    # TODO: apply a unary elementwise op (NEG, RELU, LOG, EXP, SQRT, SIGMOID)
    ## 要返回一个新的LazyBuffer
    if op.name == 'NEG':
        return LazyBuffer(-self._np)
    if op.name == 'RELU':
        return LazyBuffer(np.maximum(0, self._np))
    if op.name == 'LOG':
        return LazyBuffer(np.log(self._np))
    if op.name == 'EXP':
        return LazyBuffer(np.exp(self._np))
    if op.name == 'SQRT':
        return LazyBuffer(np.sqrt(self._np))
    if op.name == 'SIGMOID':
        return LazyBuffer(1 / (1 + np.exp(-self._np)))

LazyBuffer.e = e

# Step 8 - lazybuffer_binary_e
def lazybuffer_binary_e(self, op, other):
    # TODO: apply a binary elementwise op between two LazyBuffers, return a new LazyBuffer
    if op.name == 'ADD':
        return LazyBuffer(self._np + other._np)
    if op.name == 'SUB':
        return LazyBuffer(self._np - other._np)
    if op.name == 'MUL':
        return LazyBuffer(self._np * other._np)
    if op.name == 'DIV':
        return LazyBuffer(self._np / other._np)
    if op.name == 'CMPLT':
        return LazyBuffer((self._np < other._np).astype(np.float32))
    if op.name == 'MAX':
        return LazyBuffer(np.maximum(self._np, other._np))

# Step 9 - lazybuffer_r
def r(self, op, axis, keepdim=True):
    # TODO: reduce the underlying array along axis (SUM or MAX), keeping reduced dims as size 1
    if op.name == 'SUM':
        return LazyBuffer(self._np.sum(axis=axis,keepdims=keepdim))
    if op.name == 'MAX':
        return LazyBuffer(self._np.max(axis=axis,keepdims=keepdim))

# Step 10 - lazybuffer_reshape
def reshape(self, new_shape):
    # TODO: return a new LazyBuffer with the array reshaped to new_shape
    return LazyBuffer(self._np.reshape(new_shape))

# Step 11 - lazybuffer_expand
import numpy as np
def expand(self, new_shape):
    # TODO: broadcast this buffer's size-1 dims out to new_shape
    return LazyBuffer(np.broadcast_to(self._np, new_shape))

# Step 12 - lazybuffer_permute
def permute(self, order):
    # TODO: return a new LazyBuffer with axes reordered according to order
    return LazyBuffer(self._np.transpose(order))

# Step 13 - Function
class Function:
    def __init__(self, *tensors):
        # TODO: record needs_input_grad, requires_grad, and parents for backprop
        self.needs_input_grad = [t.requires_grad for t in tensors]
        self.requires_grad = True if any(self.needs_input_grad) else (None if None in self.needs_input_grad else False)
        if self.requires_grad == True:
            self.parents = tensors

# Step 14 - function_forward_backward_stubs
def function_forward_backward_stubs():
    # TODO: attach forward and backward stubs to Function that raise NotImplementedError
    def forward(self, *args, **kargs):
        raise NotImplementedError
    def backward(self, *args, **kargs):
        raise NotImplementedError
    Function.forward = forward
    Function.backward = backward

# Step 15 - apply
@classmethod
def apply(cls, *tensors, **kwargs):
    # TODO: build the Function, run forward on the input buffers, wrap in a
    # Tensor, and link out._ctx when a gradient is needed.
    ## 使用*和**解包成独立参数
    ctx = cls(*tensors)
    out = Tensor(ctx.forward(*[t.lazydata for t in tensors], **kwargs),requires_grad=ctx.requires_grad)
    if ctx.requires_grad == True:
        out._ctx = ctx
    return out

# Provided: attaches apply onto the Function base class. Leave this as-is.
for _obj in list(globals().values()):
    if isinstance(_obj, type):
        for _k in _obj.__mro__:
            if _k.__name__ == 'Function':
                _k.apply = apply

# Step 16 - Neg
class Neg(Function):
    def forward(self, x):
        # TODO: return a LazyBuffer holding the elementwise negation of x
        return LazyBuffer(-x._np)

    def backward(self, grad_output):
        # TODO: return the negated incoming gradient
        return LazyBuffer(-grad_output._np)

# Step 17 - Relu
UnaryOps, BinaryOps, *_ = make_op_enums()
class Relu(Function):
    def forward(self, x):
        # TODO: apply the rectified linear unit to lazy buffer x and cache the result
        self.res = x
        return x.e(UnaryOps.RELU)

    def backward(self, grad_output):
        # TODO: route the upstream gradient only through positions that were positive
        zeros = LazyBuffer.const(0.0, grad_output.shape)
        cmp = lazybuffer_binary_e(zeros,BinaryOps.CMPLT,self.res)
        return lazybuffer_binary_e(cmp,BinaryOps.MUL,grad_output)

# Step 18 - Log
UnaryOps, BinaryOps, *_ = make_op_enums()
class Log(Function):
    def forward(self, x):
        # TODO: return the natural log of x and save x for backward
        self.res = x
        return x.e(UnaryOps.LOG)

    def backward(self, grad_output):
        # TODO: return the gradient of log with respect to its input
        return lazybuffer_binary_e(grad_output, BinaryOps.DIV, self.res)

# Step 19 - Exp
UnaryOps, BinaryOps, *_ = make_op_enums()
class Exp(Function):
    def forward(self, x):
        # TODO: compute the elementwise exponential and keep what backward needs
        self.res = x.e(UnaryOps.EXP)
        return self.res

    def backward(self, grad_output):
        # TODO: turn the upstream gradient into the gradient w.r.t. the input
        return lazybuffer_binary_e(self.res, BinaryOps.MUL, grad_output)

# Step 20 - Sqrt
UnaryOps, BinaryOps, *_ = make_op_enums()
class Sqrt(Function):
    def forward(self, x):
        # TODO: compute the elementwise square root and cache it for backward
        self.res = x.e(UnaryOps.SQRT)
        return self.res

    def backward(self, grad_output):
        twos = LazyBuffer.const(2.0, self.res.shape)
        denom = lazybuffer_binary_e(self.res, BinaryOps.MUL, twos)
        return lazybuffer_binary_e(grad_output, BinaryOps.DIV, denom)

# Step 21 - Sigmoid
UnaryOps, BinaryOps, *_ = make_op_enums()
class Sigmoid(Function):
    def forward(self, x):
        # TODO: return the elementwise logistic activation of LazyBuffer x
        self.res = x.e(UnaryOps.SIGMOID)
        return self.res

    def backward(self, grad_output):
        # TODO: return grad_output times the sigmoid derivative
        ones = LazyBuffer.const(1.0, self.res.shape)
        grad1 = lazybuffer_binary_e(ones, BinaryOps.SUB, self.res)
        grad = lazybuffer_binary_e(self.res, BinaryOps.MUL, grad1)
        return lazybuffer_binary_e(grad,BinaryOps.MUL, grad_output)

# Step 22 - Add
UnaryOps, BinaryOps, *_ = make_op_enums()
class Add(Function):
    def forward(self, x, y):
        # TODO: return the elementwise sum of LazyBuffers x and y
        return lazybuffer_binary_e(x, BinaryOps.ADD, y)

    def backward(self, grad_output):
        # TODO: route grad_output to each input that requires a gradient
        return (
            grad_output if self.needs_input_grad[0] else None, 
            grad_output if self.needs_input_grad[1] else None,
        )

# Step 23 - Sub
UnaryOps, BinaryOps, *_ = make_op_enums()
class Sub(Function):
    def forward(self, x, y):
        # TODO: return the elementwise difference x - y as a LazyBuffer
        return lazybuffer_binary_e(x, BinaryOps.SUB, y)

    def backward(self, grad_output):
        # TODO: return gradients for x and y (None where grad is not needed)
        return (
            grad_output if self.needs_input_grad[0] else None,
            grad_output.e(UnaryOps.NEG) if self.needs_input_grad[1] else None,
        )

# Step 24 - Mul
UnaryOps, BinaryOps, *_ = make_op_enums()
class Mul(Function):
    def forward(self, x, y):
        # TODO: compute the elementwise product and save what backward needs
        self.x = x
        self.y = y
        return lazybuffer_binary_e(x, BinaryOps.MUL, y)

    def backward(self, grad_output):
        # TODO: return the gradient w.r.t. each input (None if not needed)
        return (
            lazybuffer_binary_e(self.y, BinaryOps.MUL, grad_output) if self.needs_input_grad[0] else None,
            lazybuffer_binary_e(self.x, BinaryOps.MUL, grad_output) if self.needs_input_grad[1] else None
        )

# Step 25 - Div
UnaryOps, BinaryOps, *_ = make_op_enums()
class Div(Function):
    def forward(self, x, y):
        # TODO: divide LazyBuffer x by y and cache inputs for backward
        self.x = x
        self.y = y
        self.y2 = lazybuffer_binary_e(y, BinaryOps.MUL, y)
        return lazybuffer_binary_e(x, BinaryOps.DIV, y)

    def backward(self, grad_output):
        # TODO: return gradients w.r.t. x and y via the quotient rule
        return (
            ## 对分子的求导应该有一个1/y
            lazybuffer_binary_e(grad_output, BinaryOps.DIV, self.y) if self.needs_input_grad[0] else None,
            lazybuffer_binary_e(self.x, BinaryOps.MUL,lazybuffer_binary_e(grad_output, BinaryOps.DIV, self.y2).e(UnaryOps.NEG)) if self.needs_input_grad[1] else None,
        )

# Step 26 - sum_function_forward
UnaryOps, BinaryOps, ReduceOps, MovementOps = make_op_enums()
class Sum(Function):
    def forward(self, x, axis, keepdim=True):
        # TODO: Reduce x with ReduceOps.SUM over axis (keepdims) and cache shape/axis.
        self.input_shape = x.shape
        self.axis = axis
        return r(x, ReduceOps.SUM, axis, keepdim=keepdim)

# Step 27 - sum_function_backward
def backward(self, grad_output):
    # TODO: broadcast the summed gradient back to the original input shape
    return expand(grad_output, self.input_shape)
Sum.backward = backward

# Step 28 - max_function_forward
_, _, ReduceOps, _ = make_op_enums()
class Max(Function):
    def forward(self, x, axis, keepdim=True):
        # TODO: reduce x with the MAX reduce op along axis and cache for backward
        self.x = x
        self.axis = axis
        self.res = r(x, ReduceOps.MAX, axis, keepdim=keepdim)
        return self.res

# Step 29 - max_function_backward
_, BinaryOps, ReduceOps, _ = make_op_enums()
def backward(self, grad_output):
    # TODO: route grad_output back to the input elements that were the maximum
    ones = LazyBuffer.const(1.0, self.x.shape)
    maxn = expand(self.res, self.x.shape)
    lt = lazybuffer_binary_e(self.x, BinaryOps.CMPLT, maxn)
    is_max = lazybuffer_binary_e(ones, BinaryOps.SUB, lt)
    div = r(is_max, ReduceOps.SUM, self.axis)
    ediv = expand(div, self.x.shape)
    ## 还要is_max/ediv只让最大值有效
    mask = lazybuffer_binary_e(is_max, BinaryOps.DIV, ediv)
    egrad = expand(grad_output, self.x.shape)
    return lazybuffer_binary_e(egrad, BinaryOps.MUL, mask)

Max.backward = backward

# Step 30 - Reshape
class Reshape(Function):
    def forward(self, x, shape):
        # TODO: cache the input shape and return x reshaped to shape
        self.input_shape = x.shape
        return reshape(x, shape)

    def backward(self, grad_output):
        # TODO: reshape the gradient back to the cached input shape
        return reshape(grad_output, self.input_shape)

# Step 31 - expand_function_forward
def expand_function_forward(ctx, x, shape):
    # TODO: cache x.shape on ctx, then broadcast x to the target shape
    ctx.input_shape = x.shape
    return expand(x, shape)

# Step 32 - expand_function_backward
UnaryOps, BinaryOps, ReduceOps, MovementOps = make_op_enums()
def expand_function_backward(ctx, grad_output):
    # TODO: Sum grad_output over the broadcast axes back to ctx.input_shape...
    for i, j in enumerate(ctx.input_shape):
        if j == 1:
            grad_output = r(grad_output, ReduceOps.SUM, axis=i)
    return grad_output

# Step 33 - permute_function_forward_backward
def permute_function_forward_backward():
    # TODO: return (forward, backward); forward reorders axes, backward inverts the order
    def forward(ctx, x, order):
        ctx.order = order
        return permute(x, order)
    def backward(ctx, grad_output):
        return permute(grad_output, argsort(ctx.order))
    return forward, backward

# Step 34 - Tensor
import numpy as np
class Tensor:
    def __init__(self, data, requires_grad=False, _ctx=None):
        # TODO: wrap data in a LazyBuffer and store grad/ctx bookkeeping
        if isinstance(data, LazyBuffer):
            self.lazydata = data
        else:
            self.lazydata = LazyBuffer(np.array(data,dtype=np.float32))
        self.requires_grad = requires_grad
        self.grad = None
        self._ctx = _ctx

    @property
    def data(self):
        # TODO: return the underlying LazyBuffer
        return self.lazydata

    @data.setter
    def data(self, value):
        # TODO: replace the underlying LazyBuffer
        if isinstance(value, LazyBuffer):
            self.lazydata = value
        else:
            self.lazydata = LazyBuffer(np.array(value))

    @property
    def shape(self):
        return self.lazydata.shape

    @property
    def dtype(self):
        return self.lazydata.dtype

    def numpy(self):
        return self.lazydata._np

# Step 35 - tensor_from_data
def tensor_from_data(data, requires_grad=False):
    # TODO: wrap a number, list, or numpy array in a LazyBuffer held by a Tensor
    return Tensor(data, requires_grad)

# Step 36 - tensor_creation_helpers
def tensor_creation_helpers():
    # TODO: return (zeros_fn, ones_fn, full_fn) building constant-filled Tensors
    def zeros_fn(shape):
        tmp = LazyBuffer.const(0.0, shape)
        return Tensor(tmp)
    def ones_fn(shape):
        tmp = LazyBuffer.const(1.0, shape)
        return Tensor(tmp)
    def full_fn(shape, value):
        tmp = LazyBuffer.const(value, shape)
        return Tensor(tmp)
    return zeros_fn, ones_fn, full_fn

# Step 37 - tensor_randn
def tensor_randn(shape, seed=None, requires_grad=False):
    # TODO: Create a Tensor of standard-normal samples for the given shape.
    src = rand((2, *shape), seed)._np
    u1, u2 = src[0], src[1]

    # Box-Muller 变换转为标准正态分布 N(0, 1)
    z = np.sqrt(-2.0 * np.log(1.0 - u1)) * np.cos(2.0 * np.pi * u2)

    return Tensor(LazyBuffer(z.astype(np.float32)), requires_grad=requires_grad)

# Step 38 - build_topological_order
def build_topological_order(tensor):
    # TODO: DFS over each node's _ctx.parents, append a node after its parents
    visit = []
    def dfs(u):
        if u._ctx:
            for v in u._ctx.parents:
                if v not in visit:
                    dfs(v)
        visit.append(u)
    dfs(tensor)
    return visit

# Step 39 - tensor_backward
_, BinaryOps, *_ = make_op_enums()
def tensor_backward(tensor):
    # TODO: seed root grad with ones, run each backward in reverse topo order
    tensor.grad = Tensor(LazyBuffer.const(1.0, tensor.shape))

    # 2. 按逆拓扑序从输出向输入遍历
    for t in reversed(build_topological_order(tensor)):
        if t._ctx is None or t.grad is None:
            continue

        # 3. 传入底层 LazyBuffer 计算各父节点的梯度
        grads = t._ctx.backward(t.grad.data)
        if not isinstance(grads, (tuple, list)):
            grads = (grads,)

        # 4. 累加梯度到需要求导的父节点
        for parent, g in zip(t._ctx.parents, grads):
            if g is None or not parent.requires_grad:
                continue
            if parent.grad is None:
                parent.grad = Tensor(g)
            else:
                parent.grad = Tensor(LazyBuffer(parent.grad.data._np + g._np))

# Step 40 - bind_unary_tensor_methods
def bind_unary_tensor_methods():
    # TODO: map neg/relu/log/exp/sqrt/sigmoid names to callables using function_apply
    ops = [
        ('neg', Neg),
        ('relu', Relu),
        ('log', Log),
        ('exp', Exp),
        ('sqrt', Sqrt),
        ('sigmoid', Sigmoid),
    ]

    def make_method(cls):
        def op(self):
            return cls.apply(self)
        return op

    res = {}
    for name, cls in ops:
        fn = make_method(cls)
        setattr(Tensor, name, fn)
        res[name] = fn

    # 顺手绑定负号运算符 -x，且不影响返回字典的键列表
    setattr(Tensor, '__neg__', res['neg'])
    return res

# Step 41 - broadcasted
class Expand(Function):
    forward = expand_function_forward
    backward = expand_function_backward
    
def broadcasted(x, y):
    if x.shape == y.shape:
        return x, y

    # 1. 左侧补 1，对齐两个张量的维度数
    ndim = max(len(x.shape), len(y.shape))
    x_shape = (1,) * (ndim - len(x.shape)) + x.shape
    y_shape = (1,) * (ndim - len(y.shape)) + y.shape

    if x.shape != x_shape:
        x = Reshape.apply(x, shape=x_shape)
    if y.shape != y_shape:
        y = Reshape.apply(y, shape=y_shape)

    # 2. 按 NumPy 广播规则计算公共目标形状
    target_shape = []
    for a, b in zip(x_shape, y_shape):
        if a != b and a != 1 and b != 1:
            raise ValueError(f"Cannot broadcast shapes {x.shape} and {y.shape}")
        target_shape.append(max(a, b))
    target_shape = tuple(target_shape)

    # 3. 仅对形状尚未达标的张量执行 Expand，已达标的保持不变
    if x.shape != target_shape:
        x = Expand.apply(x, shape=target_shape)
    if y.shape != target_shape:
        y = Expand.apply(y, shape=target_shape)

    return x, y

# Step 42 - bind_binary_tensor_methods
def bind_binary_tensor_methods():
    # TODO: attach broadcasting add/sub/mul/div methods onto the Tensor class
    op_list = [
        ('add', '__add__', Add),
        ('sub', '__sub__', Sub),
        ('mul', '__mul__', Mul),
        ('div', '__truediv__', Div)
    ]
    def cls_method(cls):
        def op(self, y):
            if not isinstance(y, Tensor):
                y = Tensor(y)
            ## 在二元操作前先广播
            x, y = broadcasted(self, y)
            return cls.apply(x, y)
        return op 
    for name, dunder, cls in op_list:
        method = cls_method(cls)
        setattr(Tensor, name, method)
        setattr(Tensor, dunder, method)

# Step 43 - bind_movement_tensor_methods
class Permute(Function):
    forward, backward = permute_function_forward_backward()
def bind_movement_tensor_methods():
    # TODO: return reshape/expand/permute methods that call function_apply on movement Functions
    op_list = [
        ('reshape', Reshape, 'shape'),
        ('expand', Expand, 'shape'),
        ('permute', Permute, 'order')
    ]
    def method(cls, kwname):
        def op(self, *args):
            ## 避免元组的二次打包
            arg = args[0] if len(args) == 1 and isinstance(args[0], (tuple, list)) else args
            return cls.apply(self, **{kwname:arg})
        return op
    res = {}
    for name, cls, kwname in op_list:
        fn = method(cls, kwname)
        setattr(Tensor, name, fn)  # 原地绑定到 Tensor 类
        res[name] = fn
    return res

# Step 44 - bind_reduce_tensor_methods
def bind_reduce_tensor_methods():
    # TODO: attach sum and max reduction methods to the Tensor class
    op_list = [
        ('sum', Sum),
        ('max', Max)
    ]
    ## max和sum保留keepdim=True，如果keepdim=False的话，使用Reshape完成操作
    def cls_method(cls):
        def op(self, axis=None, keepdim=False):
            ndim = len(self.shape)
            if axis is None:
                norm_axes = tuple(range(ndim))
                axis_arg = norm_axes
            elif isinstance(axis, int):
                norm_axis = axis + ndim if axis < 0 else axis
                norm_axes = (norm_axis,)
                axis_arg = norm_axis
            else:
                norm_axes = tuple(a + ndim if a < 0 else a for a in axis)
                axis_arg = norm_axes

            out = cls.apply(self, axis=axis_arg)
            if not keepdim:
                new_shape = tuple(s for i, s in enumerate(self.shape) if i not in norm_axes)
                out = Reshape.apply(out, shape=new_shape)
            return out
        return op

    for name, cls in op_list:
        setattr(Tensor, name, cls_method(cls))

# Step 45 - tensor_mean
def tensor_mean(x, axis=None, keepdim=False):
    # TODO: sum x over axis then divide by the number of reduced elements
    if not hasattr(Tensor, 'sum'):
        bind_reduce_tensor_methods()
    if not hasattr(Tensor, '__truediv__'):
        bind_binary_tensor_methods()
    if axis == None:
        axes = tuple(range(len(x.shape)))
    elif isinstance(axis, int):
        axes = (axis, )
    else:
        axes = tuple(axis)
    n = 1
    for ix in axes:
        n *= x.shape[ix]
    sumx = x.sum(axes, keepdim=keepdim)
    return sumx / n

# Step 46 - tensor_transpose
m = bind_movement_tensor_methods()
def tensor_transpose(x, ax1=-2, ax2=-1):
    # TODO: swap axes ax1 and ax2 of tensor x using a permutation
    axes = list(range(len(x.shape)))
    axes[ax1], axes[ax2] = axes[ax2], axes[ax1]
    axes = tuple(axes)
    return x.permute(axes)

# Step 47 - tensor_matmul_2d
bind_binary_tensor_methods()
bind_reduce_tensor_methods()
def tensor_matmul_2d(a, b):
    # TODO: Compute a 2D matrix product using reshape, expand, mul, and sum.
    ## 矩阵乘法可以视为升到三维后对应乘积在沿着dim=1求和
    ## np.broadcast_to 只能在最左侧（高位）补维，无法在中间或右侧插入新维度。
    n, m = a.shape
    m, k = b.shape
    a = a.reshape((n, m, 1)).expand((n, m, k))
    b = b.reshape((1, m, k)).expand((n, m, k))
    return (a * b).sum(1,keepdim=False)

# Step 48 - tensor_softmax
bind_reduce_tensor_methods()
bind_unary_tensor_methods()
def tensor_softmax(x, axis=-1):
    # TODO: turn logits into a probability distribution along the given axis
    x = x - x.max(axis, keepdim=True)
    x = x.exp()
    x = x / x.sum(axis, keepdim=True)
    return x

# Step 49 - tensor_log_softmax
def tensor_log_softmax(x, axis=-1):
    # TODO: compute the log of the softmax of x along axis, numerically stable
    shifted = x - x.max(axis, keepdim=True)
    log_sum_exp = shifted.exp().sum(axis, keepdim=True).log()
    out = shifted - log_sum_exp
    out.lazydata._np = out.lazydata._np.astype("float64")
    return out

# Step 50 - sparse_categorical_cross_entropy
import numpy as np
def sparse_categorical_cross_entropy(logits, labels):
    # TODO: mean negative log-probability of the correct class for each sample
    if not isinstance(logits, Tensor):
        logits = tensor_from_data(logits)
    probs = tensor_log_softmax(logits)
    labels = np.array(labels)
    n = labels.shape[0]
    ## 不能直接对probe.numpy()操作会丢失计算图
    one_hot = np.zeros(probs.shape)
    one_hot[np.arange(n), labels] = 1.0
    one_hot = tensor_from_data(one_hot)
    return -(probs * one_hot).sum() / n

# Step 51 - Linear
class Linear:
    # TODO: build randn weight [in,out] and bias [out], call computes x @ W + b
    def __init__(self, in_features, out_features, seed=None):
        self.weight = tensor_randn((in_features, out_features), seed=seed, requires_grad=True)
        self.bias = tensor_randn((out_features,), seed=seed, requires_grad=True)

    def __call__(self, x):
        out = tensor_matmul_2d(x, self.weight) + self.bias
        return out

    def parameters(self):
        return [self.weight, self.bias]

# Step 52 - MLP
class MLP:
    """Two-layer MLP: Linear -> relu -> Linear."""
    def __init__(self, in_features, hidden, out_features, seed=None):
        # TODO: build two Linear layers (in->hidden, hidden->out)
        self.l1 = Linear(in_features, hidden, seed)
        self.l2 = Linear(hidden, out_features, seed)

    def __call__(self, x):
        # TODO: apply first layer, relu, then second layer
        if not isinstance(x, Tensor):
            x = tensor_from_data(x)
        x = self.l1(x)
        x = x.relu()
        x = self.l2(x)
        return x

    def parameters(self):
        # TODO: return combined parameter list of both layers
        return self.l1.parameters() + self.l2.parameters()

# Step 53 - sgd_step
def sgd_step(parameters, learning_rate):
    # TODO: Update each parameter in place by subtracting lr times its gradient.
    for p in parameters:
        if p.grad is not None:
            updated = (p.data._np - learning_rate * p.grad.data._np).astype(p.dtype)
            p.data = LazyBuffer(updated)

# Step 54 - zero_grad
def zero_grad(parameters):
    # TODO: reset each parameter's .grad to None before the next backward pass
    for p in parameters:
        p.grad = None

# Step 55 - make_toy_digit_dataset
def make_toy_digit_dataset(num_samples, seed=0):
    # TODO: build N noisy samples around three flattened 3x3 digit prototypes
    prototypes = np.array([
        [0, 1, 0, 1, 0, 1, 0, 1, 0],  # 类别 0
        [1, 1, 1, 0, 1, 0, 1, 1, 1],  # 类别 1
        [1, 0, 1, 1, 1, 1, 1, 0, 1],  # 类别 2
    ], dtype=np.float32)

    rng = np.random.RandomState(seed)
    y = rng.randint(0, 3, size=num_samples).astype(np.int64)
    noise = 0.1 * rng.randn(num_samples, 9)

    X = (prototypes[y] + noise).astype(np.float32)
    return X, y

# Step 56 - accuracy
def accuracy(logits, labels):
    # TODO: fraction of rows whose argmax over the class axis equals the label
    if isinstance(logits, Tensor):
        logits = logits.numpy()
    if isinstance(labels, Tensor):
        labels = labels.numpy()
    else :
        labels = np.array(labels)
    return (logits.argmax(axis=1) == labels).mean()

# Step 57 - train_mlp
def train_mlp(X, y, epochs=50, learning_rate=0.1, hidden=16, seed=0):
    # TODO: build an MLP for X, y and run gradient descent, returning (model, loss_history)
    X_np = X.numpy() if isinstance(X, Tensor) else np.array(X)
    y_np = y.numpy() if isinstance(y, Tensor) else np.array(y)

    model = MLP(X_np.shape[-1], hidden, y_np.max()+1, seed)
    X_tensor = X if isinstance(X, Tensor) else tensor_from_data(X_np)

    losses = []
    for _ in range(epochs):
        zero_grad(model.parameters())
        out = model(X_tensor)
        loss = sparse_categorical_cross_entropy(out, y_np)
        tensor_backward(loss)
        losses.append(float(loss.data._np))
        sgd_step(model.parameters(), learning_rate)
    return model, losses

# Step 58 - evaluate_mlp
def evaluate_mlp(model, X_test, y_test):
    # TODO: Run the model on X_test and return its classification accuracy
    X_np = X_test.numpy() if isinstance(X_test, Tensor) else np.array(X_test)
    y_np = y_test.numpy() if isinstance(y_test, Tensor) else np.array(y_test)

    X_tensor = X_test if isinstance(X_test, Tensor) else tensor_from_data(X_np)

    out = model(X_tensor)
    return accuracy(out, y_test)

