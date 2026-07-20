import numpy as np
from matplotlib import pyplot as plt

class Neuron:
    def __init__(self, n_inputs):
        self.weights = np.random.randn(n_inputs) * 0.5
        self.bias = 0.0

    def sigmoid(self, z):
        return 1.0 / (1.0 + np.exp(-np.clip(z, -500, 500)))

    def forward(self, X):
        z = np.dot(X, self.weights) + self.bias
        return self.sigmoid(z)

    def train(self, X, y, learning_rate, epochs):
        losses = []
        for epoch in range(epochs):
            y_pred = self.forward(X)
            loss = np.mean((y_pred - y) ** 2)
            losses.append(loss)

            error = y_pred - y
            d_loss = error * y_pred * (1 - y_pred)  # derivative of sigmoid

            self.weights -= learning_rate * np.dot(X.T, d_loss) / len(X)
            self.bias -= learning_rate * np.mean(d_loss)

            print(f"Epoch {epoch+1}: loss = {loss:.6f}, weights = {self.weights}, bias = {self.bias:.6f}")
        return losses

# NOT gate dataset – targets as 1‑D
X_not = np.array([[0.0], [1.0]])
y_not = np.array([1.0, 0.0])          # now shape (2,)

neuron = Neuron(n_inputs=1)
losses = neuron.train(X_not, y_not, learning_rate=0.5, epochs=1000)

print("\n--- Inference ---")
for x in [0.0, 1.0]:
    pred = neuron.forward(np.array([[x]]))
    print(f"NOT({x:.0f}) = {pred[0]:.4f} (expected {1.0 - x:.0f})")


# --- Plots ---
plt.figure(figsize=(10, 4))
plt.plot(losses, linewidth=2)
plt.xlabel('Epoch')
plt.ylabel('Mean Squared Loss')
plt.title('Learning Curve (NOT)')
plt.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('not_learning_curve.png', dpi=150, bbox_inches='tight')
plt.show()