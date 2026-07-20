import numpy as np
import matplotlib.pyplot as plt

class NeuralNetwork:
    def __init__(self, layer_sizes):
        self.weights = []
        self.biases = []
        # He initialization (good for ReLU hidden layers)
        for i in range(len(layer_sizes) - 1):
            std = np.sqrt(2.0 / layer_sizes[i])   # He et al. 2015
            w = np.random.randn(layer_sizes[i], layer_sizes[i+1]) * std
            b = np.zeros((1, layer_sizes[i+1]))
            self.weights.append(w)
            self.biases.append(b)

    # ---- Activations ----
    def sigmoid(self, z):
        return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))

    def sigmoid_derivative(self, a):
        return a * (1 - a)

    def relu(self, z):
        return np.maximum(0, z)

    def relu_derivative(self, z):
        # derivative of ReLU w.r.t. z (z is pre-activation)
        return (z > 0).astype(float)

    # ---- Loss ----
    def binary_cross_entropy(self, y_true, y_pred):
        y_pred = np.clip(y_pred, 1e-12, 1 - 1e-12)
        return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))

    # ---- Forward (ReLU for hidden, sigmoid for output) ----
    def forward(self, X):
        self.zs = []          # store pre-activations for ReLU derivative
        activations = [X]
        for i in range(len(self.weights)):
            w, b = self.weights[i], self.biases[i]
            z = np.dot(activations[-1], w) + b
            self.zs.append(z)
            if i == len(self.weights) - 1:   # output layer
                a = self.sigmoid(z)
            else:                            # hidden layers
                a = self.relu(z)
            activations.append(a)
        return activations

    # ---- Backward ----
    def backward(self, X, y, activations, learning_rate):
        m = len(X)
        # Output layer (BCE + sigmoid) -> dZ = a - y
        dZ = activations[-1] - y
        dw = np.dot(activations[-2].T, dZ) / m
        db = np.sum(dZ, axis=0, keepdims=True) / m
        gradients_w = [dw]
        gradients_b = [db]

        # Hidden layers (ReLU)
        for l in range(len(self.weights) - 2, -1, -1):
            dA = np.dot(dZ, self.weights[l+1].T)
            dZ = dA * self.relu_derivative(self.zs[l])   # use stored z
            dw = np.dot(activations[l].T, dZ) / m
            db = np.sum(dZ, axis=0, keepdims=True) / m
            gradients_w.append(dw)
            gradients_b.append(db)

        gradients_w.reverse()
        gradients_b.reverse()

        for i in range(len(self.weights)):
            self.weights[i] -= learning_rate * gradients_w[i]
            self.biases[i] -= learning_rate * gradients_b[i]

    # ---- Training ----
    def train(self, X, y, learning_rate, epochs):
        losses = []
        weight_history = []
        for epoch in range(epochs):
            activations = self.forward(X)
            y_pred = activations[-1]
            loss = self.binary_cross_entropy(y, y_pred)
            losses.append(loss)
            weight_history.append([w.copy() for w in self.weights])
            self.backward(X, y, activations, learning_rate)
            if epoch % 500 == 0 or epoch == epochs - 1:
                print(f"Epoch {epoch+1}: loss = {loss:.6f}")
        return losses, weight_history

    def predict(self, X):
        return self.forward(X)[-1]


# XOR dataset
X_xor = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y_xor = np.array([[0], [1], [1], [0]])

# Network: 2 inputs → 2 neurons (ReLU) → 2 neurons (ReLU) → 1 output (sigmoid)
model = NeuralNetwork([2, 2, 2, 1])
losses, weight_history = model.train(X_xor, y_xor, learning_rate=0.1, epochs=5000)

# --- Inference ---
print("\n--- XOR Inference ---")
for x in X_xor:
    pred = model.predict(x.reshape(1, -1))
    expected = y_xor[np.where((X_xor == x).all(axis=1))][0, 0]    
    print(f"XOR({x[0]}, {x[1]}) = {pred[0,0]:.4f} (expected {expected:.0f})")

# --- Plots ---
plt.figure(figsize=(10, 4))
plt.plot(losses, linewidth=2)
plt.xlabel('Epoch')
plt.ylabel('Binary Cross‑Entropy Loss')
plt.title('Learning Curve (XOR)')
plt.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('xor_learning_curve.png', dpi=150, bbox_inches='tight')
plt.show()