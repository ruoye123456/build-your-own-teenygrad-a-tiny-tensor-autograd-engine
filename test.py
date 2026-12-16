"""Run with python -W error test.py. Only NumPy and the standard library are needed."""

import unittest
from contextlib import redirect_stdout
from io import StringIO

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal

import wscaffold
from wtgrad import BinaryOps, F, Function, LazyBuffer, ReduceOps, Tensor, UnaryOps


def check_grad(operation, reference, *inputs):
    """Check values and a seeded vector-Jacobian product against independent NumPy code."""
    arrays = [np.array(x, dtype=np.float64) for x in inputs]
    tensors = [Tensor(a, requires_grad=True) for a in arrays]
    result = operation(*tensors)
    expected = np.asarray(reference(*arrays))
    assert_array_equal(result.shape, expected.shape)
    assert_allclose(result.numpy(), expected, rtol=1e-10, atol=1e-12)
    seed = np.random.default_rng(113).standard_normal(expected.shape)
    result.backward(Tensor(seed))
    eps = 1e-6
    for a, t in zip(arrays, tensors, strict=True):
        numerical = np.empty_like(a)
        for index in np.ndindex(a.shape):
            saved = a[index]
            a[index] = saved + eps
            plus = np.sum(seed * reference(*arrays))
            a[index] = saved - eps
            minus = np.sum(seed * reference(*arrays))
            a[index] = saved
            numerical[index] = (plus - minus) / (2 * eps)
        assert_array_equal(t.grad.shape, a.shape)
        assert_allclose(t.grad.numpy(), numerical, rtol=2e-5, atol=2e-8)


class StorageTests(unittest.TestCase):
    def test_buffer_operators(self):
        a = LazyBuffer([1., 4.])
        b = LazyBuffer([[1.], [3.]])
        for op, ref in [(BinaryOps.ADD, np.add), (BinaryOps.SUB, np.subtract),
                        (BinaryOps.MUL, np.multiply), (BinaryOps.DIV, np.divide),
                        (BinaryOps.CMPLT, np.less), (BinaryOps.MAX, np.maximum)]:
            with self.subTest(op=op):
                assert_array_equal(a.e(op, b).numpy(), ref(a.numpy(), b.numpy()))
        assert_array_equal(a.e(UnaryOps.SQRT).numpy(), [1, 2])
        assert_array_equal((1 - 2 / a).numpy(), [-1, .5])
        assert_array_equal((a @ b).numpy(), [13])
        assert_array_equal(b.r(ReduceOps.SUM, 0).numpy(), [[4]])
        assert_array_equal(a.r(ReduceOps.MAX, keepdim=False).numpy(), 4)

    def test_buffer_errors(self):
        a = LazyBuffer(1.)
        for fn in (lambda: a.e("ADD", 1), lambda: a.e(BinaryOps.ADD),
                   lambda: a.e(UnaryOps.EXP, 2), lambda: a.r(BinaryOps.MAX),
                   lambda: a + object()):
            with self.assertRaises(TypeError):
                fn()

    def test_factories(self):
        for factory in Tensor.rand, Tensor.randn:
            a = factory(2, 3, seed=7, dtype=np.float64, requires_grad=True)
            b = factory([2, 3], seed=7, dtype=np.float64)
            assert_array_equal(a.numpy(), b.numpy())
            self.assertTrue(a.requires_grad)
            self.assertEqual(a.dtype, np.float64)
            self.assertFalse(np.array_equal(a.numpy(), factory(2, 3, seed=8).numpy()))
        self.assertEqual(Tensor.zeros(()).item(), 0.)
        assert_array_equal(Tensor.full((2,), 5).numpy(), [5, 5])
        self.assertEqual(Tensor.ones(np.int64(3)).shape, (3,))

    def test_half_random_factories(self):
        for factory in Tensor.rand, Tensor.randn:
            with self.subTest(factory=factory.__name__):
                samples = factory(50000, seed=19, dtype=np.float16).numpy()
                self.assertEqual(samples.dtype, np.float16)
                self.assertTrue(np.all(np.isfinite(samples)))
                if factory == Tensor.rand:
                    self.assertTrue(np.all((samples >= 0) & (samples < 1)))
                else:
                    self.assertAlmostEqual(float(samples.mean()), 0, delta=.03)
                    self.assertAlmostEqual(float(samples.astype(np.float32).std()), 1, delta=.03)

    def test_dtype(self):
        self.assertEqual(Tensor([1., 2.]).dtype, np.float32)
        self.assertEqual(Tensor(np.float64(.5)).dtype, np.float64)
        self.assertEqual(Tensor([1, 2], requires_grad=True).dtype, np.float32)
        self.assertEqual((2 / Tensor.ones(3)).dtype, np.float32)
        self.assertEqual(Tensor([1, 2]).dtype.kind, "i")

    def test_invalid_data(self):
        for obj in (["abc"], 1j, object(), None, np.array([{}])):
            with self.subTest(obj=obj), self.assertRaises(TypeError):
                Tensor(obj)
        with self.assertRaises(TypeError):
            Tensor(1, requires_grad=1)
        with self.assertRaises(TypeError):
            Tensor(1., requires_grad=True, dtype=np.int32)
        with self.assertRaises(TypeError):
            Tensor.ones(True)

    def test_invalid_fill(self):
        for value in ("3", [1, 2], None):
            with self.subTest(value=value), self.assertRaises(TypeError):
                Tensor.full((2,), value)

    def test_input_and_export_are_independent(self):
        src = np.arange(6., dtype=np.float32)[::-2]
        x = Tensor(src)
        src[:] = 0
        x.numpy()[:] = 1
        assert_array_equal(x.numpy(), [5, 3, 1])

    def test_assign_is_independent(self):
        x = Tensor.ones(2, requires_grad=True)
        values = np.array([3., 4.], dtype=np.float32)
        x.assign(values)
        y = x * x
        values.fill(0)
        y.sum().backward()
        assert_array_equal(x.numpy(), [3, 4])
        assert_array_equal(x.grad.numpy(), [6, 8])

    def test_seed_is_independent(self):
        x = Tensor.ones(2, requires_grad=True)
        seed = np.array([2., 3.], dtype=np.float32)
        x.backward(seed)
        seed.fill(0)
        assert_array_equal(x.grad.numpy(), [2, 3])


class OperatorTests(unittest.TestCase):
    def test_unary(self):
        for name, ref in [('neg', np.negative), ('relu', lambda x: np.maximum(x, 0)),
                          ('exp', np.exp), ('log', np.log), ('sqrt', np.sqrt),
                          ('sigmoid', lambda x: 1 / (1 + np.exp(-x)))]:
            with self.subTest(op=name):
                values = [.2, .5, 1.3] if name in ('log', 'sqrt') else [-.5, .2, .8]
                check_grad(lambda x: getattr(x, name)(), ref, values)

    def test_binary_and_broadcast(self):
        rng = np.random.default_rng(42)
        for shape, other in [((2, 1, 3), (4, 1)), ((), (2, 3)), ((0, 3), (1, 3)),
                             ((1, 1), ()), ((3,), (3,)), ((1, 2, 1), (3, 1, 2))]:
            x, y = (rng.uniform(.4, 1.7, s) for s in (shape, other))
            for name, ref in [('add', np.add), ('sub', np.subtract),
                              ('mul', np.multiply), ('div', np.divide)]:
                with self.subTest(shape=shape, other=other, op=name):
                    check_grad(lambda a, b: getattr(a, name)(b), ref, x, y)

    def test_reverse_operators(self):
        def expr(x):
            return np.array([2., 1.]) + (3 - 2 / x) * 4
        check_grad(expr, expr, [1.2, 2.1])
        check_grad(lambda x: np.eye(2) @ x, lambda x: x, [[1., 2.], [3., 4.]])

    def test_matmul(self):
        rng = np.random.default_rng(12)
        for sx, sy in [((3,), (3,)), ((3,), (2, 3, 4)), ((2, 3, 4), (4,)),
                       ((2, 1, 2, 3), (1, 3, 3, 4)), ((2, 0), (0, 4)), ((2, 3), (3, 4))]:
            with self.subTest(x=sx, y=sy):
                check_grad(lambda x, y: x @ y, np.matmul, rng.normal(size=sx), rng.normal(size=sy))

    def test_reductions(self):
        x = np.random.default_rng(18).normal(size=(2, 3, 4))
        for op in 'sum', 'max', 'mean':
            for dim in None, 0, -1, (-1, 0), (1, 2), ():
                for keep in True, False:
                    with self.subTest(op=op, dim=dim, keep=keep):
                        check_grad(lambda a: getattr(a, op)(dim=dim, keepdim=keep),
                                   lambda a: getattr(a, op)(axis=dim, keepdims=keep), x)

    def test_max_ties_and_relu_zero(self):
        x = Tensor([[0., 2., 2.], [0., 0., 0.]], True)
        x.relu().max(axis=-1).backward([4., 3.])
        assert_array_equal(x.grad.numpy(), [[0, 2, 2], [0, 0, 0]])

    def test_movement(self):
        check_grad(lambda t: t.expand(3, -1, 4).permute(-1, 0, 1).reshape(6, -1).T,
                   lambda a: np.broadcast_to(a, (3, 2, 4)).transpose(2, 0, 1).reshape(6, -1).T,
                   [[.2], [1.3]])
        check_grad(lambda t: t.transpose(0, 2), lambda a: a.swapaxes(0, 2), np.ones((2, 3, 4)))

    def test_shape_errors(self):
        x = Tensor.ones(2, 3)
        for op, error in [(lambda: x.sum(2), IndexError), (lambda: x.max(-3), IndexError),
                          (lambda: x.mean((1, -1)), ValueError), (lambda: x.sum(True), TypeError),
                          (lambda: x.sum(0, axis=1), TypeError), (lambda: x.expand(2, 4), ValueError),
                          (lambda: x.reshape(-1, -1), ValueError), (lambda: x.permute(1, 1), ValueError),
                          (lambda: x + [1, 2], ValueError), (lambda: x @ x, ValueError),
                          (lambda: x @ 1., ValueError), (lambda: x.transpose(0, 3), IndexError)]:
            with self.subTest(op=op), self.assertRaises(error):
                op()


class AutogradTests(unittest.TestCase):
    def test_random_shared_expressions(self):
        rng = np.random.default_rng(15)
        for _ in range(20):
            rows, cols = rng.integers(1, 5, size=2)
            x, b = rng.normal(size=(rows, cols)), rng.normal(size=cols)

            def expr(a, bias):
                shared = a * bias + a
                return (shared * shared - bias) / (2 + shared * shared)

            check_grad(expr, expr, x, b)

    def test_shared_graph_and_repeat(self):
        x = Tensor([1., 2.], True)
        y = x * x
        z = (y + 2 * y + x).sum()
        z.backward()
        assert_array_equal(x.grad.numpy(), [7, 13])
        z.backward()
        assert_array_equal(x.grad.numpy(), [14, 26])
        self.assertIsNone(y.grad)
        x.zero_grad()
        self.assertIsNone(x.grad)

    def test_deep_graph(self):
        x = Tensor(1., True)
        y = x
        for _ in range(3000):
            y = y + 1
        y.backward()
        self.assertEqual(x.grad.item(), 1.)

    def test_partial_gradients(self):
        for reverse in (True, False):
            x = Tensor(2., True)
            y = Tensor(4.)
            out = y / x if reverse else x / y
            out.backward()
            self.assertEqual(x.grad.item(), -1. if reverse else .25)
            self.assertIsNone(y.grad)

    def test_no_grad_restored_after_error(self):
        x = Tensor.ones(2, requires_grad=True)
        with self.assertRaisesRegex(RuntimeError, "exit"):
            with Tensor.no_grad():
                with Tensor.no_grad():
                    self.assertFalse((x * x).requires_grad)
                self.assertFalse(x.sum().requires_grad)
                raise RuntimeError("exit")
        self.assertTrue(x.sum().requires_grad)
        (x * x.detach()).sum().backward()
        assert_array_equal(x.grad.numpy(), [1, 1])

    def test_backward_and_assignment_errors(self):
        x = Tensor.ones(2, requires_grad=True)
        with self.assertRaises(ValueError):
            x.backward()
        with self.assertRaises(ValueError):
            x.backward([[1., 2.]])
        with self.assertRaises(RuntimeError):
            x.detach().sum().backward()
        with self.assertRaises(RuntimeError):
            (x + 1).assign(x)
        with self.assertRaises(ValueError):
            x.assign([1.])
        with self.assertRaises(TypeError):
            Function.apply(1.)

    def test_custom_function(self):
        class Square(Function):
            def forward(self, x):
                self.x = x
                return x * x

            def backward(self, grad):
                return 2 * self.x * grad

        check_grad(Square.apply, np.square, [-2., 1., .5])


class NumericalTests(unittest.TestCase):
    def test_extreme_logits(self):
        x = Tensor([[1000., -1000.], [-1000., 1000.]], True)
        loss = F.cross_entropy(x, [1, 0])
        self.assertEqual(loss.item(), 2000.)
        loss.backward()
        assert_array_equal(x.grad.numpy(), [[.5, -.5], [-.5, .5]])
        assert_array_equal(x.sigmoid().numpy(), np.eye(2))

    def test_integer_softmax(self):
        for dtype, values in [(np.uint8, [0, 150]), (np.int8, [-120, 120])]:
            with self.subTest(dtype=dtype):
                x = Tensor(values, dtype=dtype)
                assert_allclose(x.softmax().numpy(), [0, 1], atol=1e-12)
                assert_allclose(x.log_softmax().numpy(), [values[0] - values[1], 0], atol=1e-12)

    def test_half_cross_entropy(self):
        logits = Tensor([[60000., -60000.]], dtype=np.float16, requires_grad=True)
        loss = F.cross_entropy(logits, [1])
        self.assertEqual(loss.item(), 120000.)
        loss.backward()
        assert_array_equal(logits.grad.numpy(), [[1., -1.]])

    def test_scalar_reductions(self):
        x = Tensor(2., True)
        for dim in 0, -1:
            self.assertEqual(x.sum(dim).item(), 2.)
            self.assertEqual(x.mean(dim).item(), 2.)
            self.assertEqual(x.max(dim).item(), 2.)
        self.assertEqual(x.softmax().item(), 1.)
        x.log_softmax().backward()
        self.assertEqual(x.grad.item(), 0.)

    def test_half_mean(self):
        x = Tensor.ones(70000, dtype=np.float16, requires_grad=True)
        m = x.mean()
        self.assertEqual(m.item(), 1.)
        m.backward()
        assert_array_equal(x.grad.numpy(), np.full(x.shape, 1 / 70000, dtype=np.float16))

    def test_half_softmax(self):
        x = Tensor.zeros(70000, dtype=np.float16)
        self.assertAlmostEqual(float(x.softmax().numpy().sum(dtype=np.float64)), 1., delta=.003)
        assert_allclose(x.log_softmax().numpy(), -np.log(70000), rtol=.001)

    def test_softmax_axes(self):
        a = np.random.default_rng(7).normal(size=(2, 3, 2))
        for dim in (0, 1, -1):
            def probs(x):
                return np.exp(x) / np.exp(x).sum(axis=dim, keepdims=True)
            check_grad(lambda x: F.softmax(x, dim), probs, a)
            check_grad(lambda x: x.log_softmax(axis=dim), lambda x: np.log(probs(x)), a)

    def test_cross_entropy_reductions(self):
        values = [[.1, .2, -.9], [1.5, -.1, .3]]
        labels = [0, 2]
        for mode in ('none', 'sum', 'mean'):
            def reference(a):
                losses = np.log(np.exp(a).sum(axis=1)) - a[[0, 1], labels]
                return losses if mode == 'none' else getattr(losses, mode)()
            check_grad(lambda x: F.cross_entropy(x, Tensor(labels), reduction=mode), reference, values)

    def test_invalid_labels(self):
        logits = Tensor.ones(2, 3)
        for labels, error in [([1., 0.], TypeError), ([-1, 1], ValueError), ([0, 3], ValueError),
                              ([1], ValueError), ([[0], [1]], ValueError), ([True, False], TypeError)]:
            with self.subTest(labels=labels), self.assertRaises(error):
                F.cross_entropy(logits, labels)
        with self.assertRaises(ValueError):
            F.cross_entropy(logits, [0, 1], reduction="invalid")
        with self.assertRaises(ValueError):
            F.cross_entropy(Tensor.ones(0, 2), [])

    def test_linear(self):
        rng = np.random.default_rng(1)
        x, w, b = rng.normal(size=(2, 3, 4)), rng.normal(size=(5, 4)), rng.normal(size=5)
        check_grad(F.linear, lambda a, w, b: a @ w.T + b, x, w, b)
        check_grad(F.linear, lambda a, w: a @ w.T, x, w)
        with self.assertRaises(ValueError):
            F.linear(Tensor(x), Tensor(w.T))
        with self.assertRaises(ValueError):
            F.linear(Tensor(x), Tensor(w), Tensor.ones(1, 5))

    def test_training_and_learning_rate(self):
        x, y = wscaffold.make_toy_digit_dataset(200, seed=0)
        with redirect_stdout(StringIO()):
            _, frozen = wscaffold.train_mlp(x, y, epochs=3, learning_rate=0.)
            params, losses = wscaffold.train_mlp(x, y)
        assert_array_equal(frozen, [losses[0]] * 3)
        self.assertTrue(np.all(np.isfinite(losses)))
        self.assertLess(losses[-1], .05)
        test_x, test_y = wscaffold.make_toy_digit_dataset(60, seed=1)
        with Tensor.no_grad():
            self.assertGreaterEqual(wscaffold.accuracy(wscaffold.mlp(test_x, params), test_y), .95)


if __name__ == "__main__":
    unittest.main()
