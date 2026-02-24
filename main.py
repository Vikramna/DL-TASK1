import numpy as np
import matplotlib.pyplot as plt
import gzip
import pickle

# =========================================================
# DATA LOADING (MNIST - mnist.pkl.gz format)
# =========================================================

def load_mnist(path="mnist.pkl.gz"):
    with gzip.open(path, 'rb') as f:
        train, val, test = pickle.load(f, encoding='latin1')
    return train, val, test

def one_hot(y, num_classes=10):
    return np.eye(num_classes)[y]

# =========================================================
# ===================== MLP ===============================
# =========================================================

class MLP:
    def __init__(self, input_size, hidden_size, output_size, activation="relu"):
        self.W1 = np.random.randn(input_size, hidden_size) * 0.01
        self.b1 = np.zeros((1, hidden_size))
        self.W2 = np.random.randn(hidden_size, output_size) * 0.01
        self.b2 = np.zeros((1, output_size))
        self.activation_type = activation

    def relu(self, z):
        return np.maximum(0, z)

    def relu_deriv(self, z):
        return (z > 0).astype(float)

    def sigmoid(self, z):
        return 1 / (1 + np.exp(-z))

    def sigmoid_deriv(self, a):
        return a * (1 - a)

    def softmax(self, z):
        exp = np.exp(z - np.max(z, axis=1, keepdims=True))
        return exp / np.sum(exp, axis=1, keepdims=True)

    def forward(self, X):
        self.z1 = X @ self.W1 + self.b1
        if self.activation_type == "relu":
            self.a1 = self.relu(self.z1)
        else:
            self.a1 = self.sigmoid(self.z1)

        self.z2 = self.a1 @ self.W2 + self.b2
        self.a2 = self.softmax(self.z2)
        return self.a2

    def loss(self, y_true, y_pred):
        m = y_true.shape[0]
        return -np.sum(y_true * np.log(y_pred + 1e-9)) / m

    def backward(self, X, y_true, lr):
        m = X.shape[0]

        dz2 = self.a2 - y_true
        dW2 = self.a1.T @ dz2 / m
        db2 = np.sum(dz2, axis=0, keepdims=True) / m

        if self.activation_type == "relu":
            dz1 = dz2 @ self.W2.T * self.relu_deriv(self.z1)
        else:
            dz1 = dz2 @ self.W2.T * self.sigmoid_deriv(self.a1)

        dW1 = X.T @ dz1 / m
        db1 = np.sum(dz1, axis=0, keepdims=True) / m

        self.W1 -= lr * dW1
        self.b1 -= lr * db1
        self.W2 -= lr * dW2
        self.b2 -= lr * db2


# =========================================================
# ================= AUTOENCODER ===========================
# =========================================================

class Autoencoder:
    def __init__(self, input_size=784, hidden_size=64, sparse=False, l1_lambda=1e-3):
        self.W1 = np.random.randn(input_size, hidden_size) * 0.01
        self.b1 = np.zeros((1, hidden_size))
        self.W2 = np.random.randn(hidden_size, input_size) * 0.01
        self.b2 = np.zeros((1, input_size))
        self.sparse = sparse
        self.l1_lambda = l1_lambda

    def relu(self, z):
        return np.maximum(0, z)

    def relu_deriv(self, z):
        return (z > 0).astype(float)

    def forward(self, X):
        self.z1 = X @ self.W1 + self.b1
        self.a1 = self.relu(self.z1)
        self.z2 = self.a1 @ self.W2 + self.b2
        return self.z2

    def loss(self, X, X_hat):
        mse = np.mean((X - X_hat) ** 2)
        if self.sparse:
            l1 = self.l1_lambda * np.sum(np.abs(self.a1)) / X.shape[0]
            return mse + l1
        return mse

    def backward(self, X, X_hat, lr):
        m = X.shape[0]

        dz2 = (X_hat - X) / m
        dW2 = self.a1.T @ dz2
        db2 = np.sum(dz2, axis=0, keepdims=True)

        dz1 = dz2 @ self.W2.T * self.relu_deriv(self.z1)

        if self.sparse:
            dz1 += self.l1_lambda * np.sign(self.a1)

        dW1 = X.T @ dz1
        db1 = np.sum(dz1, axis=0, keepdims=True)

        self.W1 -= lr * dW1
        self.b1 -= lr * db1
        self.W2 -= lr * dW2
        self.b2 -= lr * db2


# =========================================================
# ====================== RBM ==============================
# =========================================================

class RBM:
    def __init__(self, visible=784, hidden=128, lr=0.01):
        self.W = np.random.randn(visible, hidden) * 0.01
        self.bv = np.zeros((1, visible))
        self.bh = np.zeros((1, hidden))
        self.lr = lr

    def sigmoid(self, x):
        return 1 / (1 + np.exp(-x))

    def sample_h(self, v):
        prob = self.sigmoid(v @ self.W + self.bh)
        return prob, (prob > np.random.rand(*prob.shape)).astype(float)

    def sample_v(self, h):
        prob = self.sigmoid(h @ self.W.T + self.bv)
        return prob, (prob > np.random.rand(*prob.shape)).astype(float)

    def train(self, X, epochs=5):
        errors = []
        for epoch in range(epochs):
            ph_prob, ph_sample = self.sample_h(X)
            pv_prob, pv_sample = self.sample_v(ph_sample)
            ph_prob2, _ = self.sample_h(pv_sample)

            self.W += self.lr * (X.T @ ph_prob - pv_sample.T @ ph_prob2) / X.shape[0]
            self.bv += self.lr * np.mean(X - pv_sample, axis=0)
            self.bh += self.lr * np.mean(ph_prob - ph_prob2, axis=0)

            error = np.mean((X - pv_sample) ** 2)
            errors.append(error)
            print("RBM Epoch:", epoch, "Error:", error)

        return errors


# =========================================================
# ====================== MAIN =============================
# =========================================================

if __name__ == "__main__":

    train, val, test = load_mnist()
    X_train, y_train = train
    X_test, y_test = test

    y_train_oh = one_hot(y_train)

    # ================= MLP TRAINING =================
    print("\nTraining MLP...\n")
    mlp = MLP(784, 128, 10, activation="relu")
    epochs = 10
    lr = 0.01
    batch_size = 64

    losses = []
    accuracies = []

    for epoch in range(epochs):
        for i in range(0, len(X_train), batch_size):
            X_batch = X_train[i:i+batch_size]
            y_batch = y_train_oh[i:i+batch_size]

            preds = mlp.forward(X_batch)
            loss = mlp.loss(y_batch, preds)
            mlp.backward(X_batch, y_batch, lr)

        losses.append(loss)
        preds = mlp.forward(X_train)
        acc = np.mean(np.argmax(preds, axis=1) == y_train)
        accuracies.append(acc)
        print("Epoch:", epoch, "Loss:", loss, "Acc:", acc)

    plt.plot(losses)
    plt.title("MLP Loss")
    plt.show()

    # ================= AUTOENCODER =================
    print("\nTraining Autoencoder...\n")
    ae = Autoencoder(hidden_size=64, sparse=True)
    ae_losses = []

    for epoch in range(10):
        X_hat = ae.forward(X_train)
        loss = ae.loss(X_train, X_hat)
        ae.backward(X_train, X_hat, lr=0.001)
        ae_losses.append(loss)
        print("AE Epoch:", epoch, "Loss:", loss)

    plt.plot(ae_losses)
    plt.title("Autoencoder Loss")
    plt.show()

    # Reconstruction Example
    X_sample = X_test[:5]
    X_recon = ae.forward(X_sample)

    for i in range(5):
        plt.subplot(2,5,i+1)
        plt.imshow(X_sample[i].reshape(28,28), cmap="gray")
        plt.axis("off")

        plt.subplot(2,5,i+6)
        plt.imshow(X_recon[i].reshape(28,28), cmap="gray")
        plt.axis("off")
    plt.show()

    # Outlier Detection
    recon_error = np.mean((X_test - ae.forward(X_test))**2, axis=1)
    threshold = np.percentile(recon_error, 95)
    print("Outlier Threshold:", threshold)

    # ================= RBM =================
    print("\nTraining RBM...\n")
    rbm = RBM()
    rbm_errors = rbm.train(X_train[:10000], epochs=5)

    plt.plot(rbm_errors)
    plt.title("RBM Reconstruction Error")
    plt.show()

    # Visualize RBM Filters
    for i in range(10):
        plt.subplot(2,5,i+1)
        plt.imshow(rbm.W[:,i].reshape(28,28), cmap="gray")
        plt.axis("off")
    plt.show()