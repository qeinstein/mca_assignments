import numpy as np
import matplotlib.pyplot as plt

# Generate Noisy Linear Data 
np.random.seed(42)
X = 2 * np.random.rand(100, 1)

noise = np.random.randn(100, 1)
y = 4 * X + 3 + noise


# Gradient Descent 
def fit_line(X, y, lr, epochs=500):
    """
    Fits a line y = wX + b using gradient descent.

    Args:
        X      : feature array, shape (n, 1)
        y      : target array, shape (n, 1)
        lr     : learning rate (alpha)
        epochs : number of training iterations

    Returns:
        w          : learned weight
        b          : learned bias
        loss_history: list of MSE loss at every epoch
    """
    n = len(X)
    w = 0.0
    b = 0.0
    loss_history = []

    for epoch in range(epochs):
        # Forward pass — predictions
        y_pred = w * X + b

        # MSE loss
        loss = (1 / n) * np.sum((y_pred - y) ** 2)
        loss_history.append(loss)

        # Gradients
        dw = (2 / n) * np.sum((y_pred - y) * X)
        db = (2 / n) * np.sum(y_pred - y)

        # Parameter updates
        w = w - lr * dw
        b = b - lr * db

    return w, b, loss_history


#Experiment with Three Learning Rates 
EPOCHS = 500

configs = [
    {"lr": 0.001, "label": "α = 0.001  (too slow)",   "color": "steelblue"},
    {"lr": 0.1,   "label": "α = 0.1    (healthy)",     "color": "seagreen"},
    {"lr": 0.9,   "label": "α = 0.9    (diverging)",   "color": "crimson"},
]

results = {}
for cfg in configs:
    w, b, losses = fit_line(X, y, lr=cfg["lr"], epochs=EPOCHS)
    results[cfg["lr"]] = {"w": w, "b": b, "losses": losses}
    print(f"lr={cfg['lr']:5}  →  w={w:.4f},  b={b:.4f},  "
          f"final_loss={losses[-1]:.4f}")


# Visualization
# fig, ax = plt.subplots(figsize=(10, 6))

# for cfg in configs:
#     losses = results[cfg["lr"]]["losses"]
#     ax.plot(range(1, EPOCHS + 1), losses,
#             label=cfg["label"],
#             color=cfg["color"],
#             linewidth=2)

# ax.set_title("Gradient Descent — Loss Convergence by Learning Rate", fontsize=14, fontweight="bold")
# ax.set_xlabel("Epoch", fontsize=12)
# ax.set_ylabel("MSE Loss", fontsize=12)
# ax.legend(fontsize=11)
# ax.grid(True, linestyle="--", alpha=0.5)

# plt.tight_layout()
# plt.savefig("loss_convergence.png", dpi=150)
# plt.show()

# print("\nChart saved → loss_convergence.png")
fig, ax = plt.subplots(figsize=(10, 6))

for cfg in configs:
    losses = results[cfg["lr"]]["losses"]

    # Replace inf/nan with NaN so matplotlib skips those points
    losses_clean = [l if np.isfinite(l) else np.nan for l in losses]

    ax.plot(range(1, EPOCHS + 1), losses_clean,
            label=cfg["label"],
            color=cfg["color"],
            linewidth=2)

ax.set_title("Gradient Descent — Loss Convergence by Learning Rate", fontsize=14, fontweight="bold")
ax.set_xlabel("Epoch", fontsize=12)
ax.set_ylabel("MSE Loss", fontsize=12)
ax.legend(fontsize=11)
ax.grid(True, linestyle="--", alpha=0.5)

plt.tight_layout()
plt.savefig("loss_convergence.png", dpi=150)
plt.show()