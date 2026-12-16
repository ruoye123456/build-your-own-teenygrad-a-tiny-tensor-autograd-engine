"""Run 'python wscaffold.py' to check autograd and train the toy digit MLP."""

import numpy as np

from wtgrad import BinaryOps, FTensor as F, LazyBuffer, Tensor, UnaryOps


def check_operations():
    buf = LazyBuffer([1.0, 2.0])
    np.testing.assert_array_equal(buf.e(UnaryOps.NEG).numpy(), [-1, -2])
    np.testing.assert_array_equal(buf.e(BinaryOps.ADD, buf).numpy(), [2, 4])
    np.testing.assert_array_equal((3 - buf * 2).numpy(), [1, -1])
    with np.testing.assert_raises(TypeError):
        buf.e(BinaryOps.ADD)
    with np.testing.assert_raises(TypeError):
        Tensor(["x"])
    with np.testing.assert_raises(ValueError):
        F.cross_entropy(Tensor.ones(1, 2), [-1])

    x = Tensor([[1, 3, 3], [2, 2, 0]], requires_grad=True)
    x.max(dim=-1).backward([2, 4])
    np.testing.assert_array_equal(x.grad.numpy(), [[0, 1, 1], [2, 2, 0]])
    x.zero_grad()
    shared = x * x
    loss = (shared + 2 * shared).sum()
    loss.backward()
    loss.backward()
    np.testing.assert_allclose(x.grad.numpy(), 12 * x.numpy())

    b = Tensor.ones(3, requires_grad=True)
    b.expand(2, -1).T.mean(axis=1).sum().backward()
    np.testing.assert_allclose(b.grad.numpy(), np.ones(3))
    with Tensor.no_grad():
        np.testing.assert_equal((x + b).requires_grad, False)

    # Batched matmul shares a single vector across both matrices.
    matrices = Tensor(np.arange(12.).reshape(2, 2, 3), requires_grad=True)
    vector = Tensor([1., 2., 3.], requires_grad=True)
    result = matrices @ vector
    np.testing.assert_allclose(result.numpy(), [[8, 26], [44, 62]])
    result.sum().backward()
    np.testing.assert_allclose(vector.grad.numpy(), [18, 22, 26])
    np.testing.assert_allclose(matrices.grad.numpy(), np.tile([1, 2, 3], (2, 2, 1)))

    z = Tensor([1., 2., 4.], requires_grad=True)
    (3 - 2 / z).sum().backward()
    np.testing.assert_allclose(z.grad.numpy(), [2, 0.5, 0.125])
    with np.testing.assert_raises(ValueError):
        z.backward()

    logits = Tensor([[1000., -1000.], [-1000., 1000.]])
    np.testing.assert_allclose(F.softmax(logits).numpy(), np.eye(2))
    np.testing.assert_allclose(F.cross_entropy(logits, [1, 0]).item(), 2000.)


def check_gradients():
    """Compare each input's gradient with central differences of a NumPy reference."""
    x = np.array([[0.2, -0.4], [0.7, 0.3], [-0.2, 0.6]])
    w = np.array([[0.5, 0.1], [-0.7, 0.4], [0.8, -0.3]])
    b = np.array([0.1, -0.2, 0.3])
    labels = np.array([2, 0, 1])
    inputs = [x, w, b]
    params = [Tensor(a, requires_grad=True) for a in inputs]
    logits = F.linear(params[0].sigmoid(), params[1], params[2])
    loss = F.cross_entropy(logits, Tensor(labels))
    loss.backward()

    def reference():
        scores = (1 / (1 + np.exp(-x))) @ w.T + b
        return (np.log(np.exp(scores).sum(axis=1)) - scores[np.arange(3), labels]).mean()

    np.testing.assert_allclose(loss.item(), reference(), rtol=1e-10)
    eps = 1e-6
    for array, param in zip(inputs, params):
        expected = np.empty_like(array)
        for index in np.ndindex(array.shape):
            value = array[index]
            array[index] = value + eps
            plus = reference()
            array[index] = value - eps
            minus = reference()
            array[index] = value
            expected[index] = (plus - minus) / (2 * eps)
        np.testing.assert_allclose(param.grad.numpy(), expected, rtol=1e-6, atol=1e-9)


def make_toy_digit_dataset(num_samples, seed):
    prototypes = np.array([
        [0, 1, 0, 1, 0, 1, 0, 1, 0],
        [1, 1, 1, 0, 1, 0, 1, 1, 1],
        [1, 0, 1, 1, 1, 1, 1, 0, 1],
    ], dtype=np.float32)
    rng = np.random.RandomState(seed)
    labels = rng.randint(0, len(prototypes), size=num_samples)
    features = prototypes[labels] + 0.1 * rng.randn(num_samples, 9)
    return Tensor(features.astype(np.float32)), labels


def init_layer(in_features, out_features, seed):
    # Preserve the scaffold's random draws, then store weights in F.linear order.
    weight = Tensor.randn(in_features, out_features, seed=seed).T
    bias = Tensor.randn(out_features, seed=seed, requires_grad=True)
    return Tensor(weight, requires_grad=True), bias


def mlp(x, params):
    w1, b1, w2, b2 = params
    hidden = F.relu(F.linear(x, w1, b1))
    return F.linear(hidden, w2, b2)


def accuracy(logits, labels):
    return float((logits.numpy().argmax(axis=1) == labels).mean())


def train_mlp(x, labels, epochs=30, learning_rate=0.1, hidden=16, seed=0):
    params = (*init_layer(x.shape[1], hidden, seed),
              *init_layer(hidden, int(labels.max()) + 1, seed))
    losses = []
    for epoch in range(epochs):
        for p in params:
            p.zero_grad()
        logits = mlp(x, params)
        loss = F.cross_entropy(logits, labels)
        if epoch == 0:
            print("initial accuracy:", accuracy(logits, labels))
        losses.append(loss.item())
        loss.backward()
        with Tensor.no_grad():
            for p in params:
                p.assign(p - learning_rate * p.grad)
    return params, losses


def main():
    check_operations()
    check_gradients()
    print("Operation and numerical gradient checks passed.")
    x_train, y_train = make_toy_digit_dataset(200, seed=0)
    x_test, y_test = make_toy_digit_dataset(60, seed=1)
    params, losses = train_mlp(x_train, y_train)
    with Tensor.no_grad():
        test_acc = accuracy(mlp(x_test, params), y_test)
    print(f"loss[0], loss[-1]: {losses[0]:.4f} {losses[-1]:.4f}")
    print("test accuracy:", test_acc)
    if not np.isfinite(losses).all() or losses[-1] >= losses[0] or test_acc < 0.95:
        raise AssertionError("Toy digit training failed to converge")


if __name__ == "__main__":
    main()
