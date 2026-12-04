import math
import time


class LCG:
    state: int

    def __init__(self, seed: int):
        self.state = seed

    def next_float(self) -> float:
        # Deterministic 32-bit LCG -> uniform float in [-0.5, 0.5]
        self.state = (1664525 * self.state + 1013904223) & 0xFFFFFFFF
        return (float(self.state) / 4294967296.0) - 0.5


def relu(x: float) -> float:
    return x if x > 0.0 else 0.0


def sigmoid(x: float) -> float:
    if x >= 0.0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    else:
        z = math.exp(x)
        return z / (1.0 + z)


def generate_dataset(n_samples: int, in_dim: int, rng: LCG):
    xs = [[0.0] * in_dim for _ in range(n_samples)]
    ys = [0.0] * n_samples
    for i in range(n_samples):
        row = xs[i]
        score = 0.0
        for j in range(in_dim):
            val = rng.next_float() * 2.0
            row[j] = val
            if j % 2 == 0:
                score += val * val
            else:
                score -= val * 0.8
        # Non-linear synthetic binary classification target
        ys[i] = 1.0 if math.sin(score) + 0.25 * score > 0.2 else 0.0
    return xs, ys


def train_mlp():
    n_samples = 256
    in_dim = 32
    h1_dim = 64
    h2_dim = 32
    epochs = 200
    lr = 0.05

    rng = LCG(42)
    xs, ys = generate_dataset(n_samples, in_dim, rng)

    scale1 = math.sqrt(2.0 / float(in_dim))
    scale2 = math.sqrt(2.0 / float(h1_dim))
    scale3 = math.sqrt(1.0 / float(h2_dim))

    w1 = [rng.next_float() * scale1 for _ in range(in_dim * h1_dim)]
    b1 = [0.0] * h1_dim

    w2 = [rng.next_float() * scale2 for _ in range(h1_dim * h2_dim)]
    b2 = [0.0] * h2_dim

    w3 = [rng.next_float() * scale3 for _ in range(h2_dim)]
    b3 = 0.0

    h1 = [0.0] * h1_dim
    z1 = [0.0] * h1_dim
    h2 = [0.0] * h2_dim
    z2 = [0.0] * h2_dim

    dw1 = [0.0] * (in_dim * h1_dim)
    db1 = [0.0] * h1_dim
    dw2 = [0.0] * (h1_dim * h2_dim)
    db2 = [0.0] * h2_dim
    dw3 = [0.0] * h2_dim

    dh2 = [0.0] * h2_dim
    dz2 = [0.0] * h2_dim
    dh1 = [0.0] * h1_dim
    dz1 = [0.0] * h1_dim

    initial_loss = 0.0
    final_loss = 0.0
    inv_n = 1.0 / float(n_samples)

    for epoch in range(epochs):
        for i in range(in_dim * h1_dim):
            dw1[i] = 0.0
        for i in range(h1_dim):
            db1[i] = 0.0
        for i in range(h1_dim * h2_dim):
            dw2[i] = 0.0
        for i in range(h2_dim):
            db2[i] = 0.0
            dw3[i] = 0.0
        db3 = 0.0

        epoch_loss = 0.0

        for s in range(n_samples):
            x = xs[s]
            y = ys[s]

            # Forward Layer 1: Linear + ReLU
            for j in range(h1_dim):
                acc = b1[j]
                for i in range(in_dim):
                    acc += x[i] * w1[i * h1_dim + j]
                z1[j] = acc
                h1[j] = relu(acc)

            # Forward Layer 2: Linear + ReLU
            for k in range(h2_dim):
                acc = b2[k]
                for j in range(h1_dim):
                    acc += h1[j] * w2[j * h2_dim + k]
                z2[k] = acc
                h2[k] = relu(acc)

            # Forward Layer 3: Linear + Sigmoid
            z3 = b3
            for k in range(h2_dim):
                z3 += h2[k] * w3[k]
            pred = sigmoid(z3)

            # Binary Cross-Entropy Loss
            eps = 1e-12
            p_clamped = min(max(pred, eps), 1.0 - eps)
            epoch_loss += -(y * math.log(p_clamped) + (1.0 - y) * math.log(1.0 - p_clamped))

            # Backward Layer 3
            dz3 = pred - y
            db3 += dz3
            for k in range(h2_dim):
                dw3[k] += h2[k] * dz3
                dh2[k] = w3[k] * dz3
                dz2[k] = dh2[k] if z2[k] > 0.0 else 0.0
                db2[k] += dz2[k]

            # Backward Layer 2
            for j in range(h1_dim):
                acc_grad = 0.0
                base = j * h2_dim
                h1_val = h1[j]
                for k in range(h2_dim):
                    dz2_k = dz2[k]
                    dw2[base + k] += h1_val * dz2_k
                    acc_grad += w2[base + k] * dz2_k
                dh1[j] = acc_grad
                dz1[j] = acc_grad if z1[j] > 0.0 else 0.0
                db1[j] += dz1[j]

            # Backward Layer 1
            for i in range(in_dim):
                x_val = x[i]
                base = i * h1_dim
                for j in range(h1_dim):
                    dw1[base + j] += x_val * dz1[j]

        epoch_loss *= inv_n
        if epoch == 0:
            initial_loss = epoch_loss
        if epoch == epochs - 1:
            final_loss = epoch_loss

        # Gradient Descent parameter update
        step = lr * inv_n
        for i in range(in_dim * h1_dim):
            w1[i] -= step * dw1[i]
        for j in range(h1_dim):
            b1[j] -= step * db1[j]
        for i in range(h1_dim * h2_dim):
            w2[i] -= step * dw2[i]
        for k in range(h2_dim):
            b2[k] -= step * db2[k]
            w3[k] -= step * dw3[k]
        b3 -= step * db3

    # Evaluate final training accuracy
    correct = 0
    for s in range(n_samples):
        x = xs[s]
        y = ys[s]
        for j in range(h1_dim):
            acc = b1[j]
            for i in range(in_dim):
                acc += x[i] * w1[i * h1_dim + j]
            h1[j] = relu(acc)
        for k in range(h2_dim):
            acc = b2[k]
            for j in range(h1_dim):
                acc += h1[j] * w2[j * h2_dim + k]
            h2[k] = relu(acc)
        z3 = b3
        for k in range(h2_dim):
            z3 += h2[k] * w3[k]
        pred = sigmoid(z3)
        pred_label = 1.0 if pred >= 0.5 else 0.0
        if pred_label == y:
            correct += 1

    accuracy = (float(correct) / float(n_samples)) * 100.0
    return initial_loss, final_loss, accuracy


def main():
    t0 = time.time()
    init_loss, final_loss, acc = train_mlp()
    t1 = time.time()
    print(f"Initial Loss: {init_loss:.6f} | Final Loss: {final_loss:.6f} | Accuracy: {acc:.2f}%")
    print(f"MLP Training completed in {t1 - t0:.6f} seconds.")


if __name__ == "__main__":
    main()
