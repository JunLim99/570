import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import datasets, transforms
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec

torch.manual_seed(42)

# -------------------------
# Model
# -------------------------

class MLP(nn.Module):
    """Configurable MLP with optional Batch Normalization and choice of activation."""

    def __init__(self, use_bn: bool, depth: int = 6, hidden_dim: int = 100, activation: str = "sigmoid"):
        """
        Args:
            use_bn:     Whether to insert BatchNorm1d after each linear layer.
            depth:      Total number of hidden layers.
            hidden_dim: Width of each hidden layer.
            activation: 'sigmoid' or 'relu'.
        """
        super().__init__()

        act_fn = nn.Sigmoid() if activation == "sigmoid" else nn.ReLU()

        def block(in_dim, out_dim):
            layers = [nn.Linear(in_dim, out_dim)]
            if use_bn:
                layers.append(nn.BatchNorm1d(out_dim))
            layers.append(act_fn)
            return layers

        layers = [nn.Flatten()]
        layers += block(784, hidden_dim)
        for _ in range(depth - 1):
            layers += block(hidden_dim, hidden_dim)
        layers += [nn.Linear(hidden_dim, 10)]
        self.net = nn.Sequential(*layers)

    def forward(self, x):
        return self.net(x)


# -------------------------
# Train / Eval
# -------------------------

def run_epoch(model, loader, optimizer=None, device="cpu"):
    """Run one training or evaluation epoch. Returns (avg_loss, accuracy)."""
    training = optimizer is not None
    model.train() if training else model.eval()
    loss_sum, correct, total = 0.0, 0, 0

    with torch.set_grad_enabled(training):
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            if training:
                optimizer.zero_grad()
            logits = model(x)
            loss = F.cross_entropy(logits, y)
            if training:
                loss.backward()
                optimizer.step()
            loss_sum += loss.item() * x.size(0)
            correct  += (logits.argmax(1) == y).sum().item()
            total    += x.size(0)

    return loss_sum / total, correct / total


def train_model(use_bn, activation, lr, train_loader, test_loader,
                depth=6, epochs=8, device="cpu"):
    """Train a single model config and return loss/accuracy history."""
    model = MLP(use_bn=use_bn, depth=depth, activation=activation).to(device)
    optimizer = torch.optim.SGD(model.parameters(), lr=lr, momentum=0.9)
    history = {"train_loss": [], "test_acc": []}

    for ep in range(1, epochs + 1):
        tr_loss, _      = run_epoch(model, train_loader, optimizer, device)
        _,       te_acc = run_epoch(model, test_loader,  None,      device)
        history["train_loss"].append(tr_loss)
        history["test_acc"].append(te_acc)
        print(f"  Epoch {ep:02d}: loss={tr_loss:.4f}  acc={te_acc*100:.2f}%")

    return history


# -------------------------
# Experiment 1 — LR sweep
# -------------------------

def experiment_lr_sweep(train_loader, test_loader, device, epochs=8):
    """
    Train BN and NoBN models across a range of learning rates.
    Identifies the stability limits of each configuration.
    """
    learning_rates = [0.01, 0.1, 0.5, 1.0]
    results = {}  # (name, lr) -> history

    for lr in learning_rates:
        for name, use_bn in [("NoBN", False), ("BN", True)]:
            key = (name, lr)
            print(f"\n--- {name} | LR={lr} ---")
            results[key] = train_model(
                use_bn=use_bn, activation="sigmoid", lr=lr,
                train_loader=train_loader, test_loader=test_loader,
                epochs=epochs, device=device
            )

    # Plot: final test accuracy vs LR for BN vs NoBN
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("LR Sweep: BN vs NoBN (Sigmoid, depth=6)", fontsize=13)

    for ax, metric, ylabel in zip(
        axes,
        ["test_acc", "train_loss"],
        ["Final Test Accuracy", "Final Train Loss"]
    ):
        bn_vals   = [results[("BN",   lr)][metric][-1] for lr in learning_rates]
        nobn_vals = [results[("NoBN", lr)][metric][-1] for lr in learning_rates]

        ax.plot(learning_rates, nobn_vals, "o-", label="NoBN", color="steelblue")
        ax.plot(learning_rates, bn_vals,   "o-", label="BN",   color="darkorange")
        ax.set_xlabel("Learning Rate")
        ax.set_ylabel(ylabel)
        ax.set_xscale("log")
        ax.set_title(ylabel + " at Final Epoch")
        ax.legend()
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("figure_lr_sweep.png", dpi=200)
    print("\nSaved: figure_lr_sweep.png")

    # Also plot training curves for each LR side by side
    fig, axes = plt.subplots(2, len(learning_rates), figsize=(18, 7), sharey="row")
    fig.suptitle("Test Accuracy Curves per LR: BN vs NoBN", fontsize=13)

    for col, lr in enumerate(learning_rates):
        epx = range(1, epochs + 1)
        for row, metric, ylabel in [(0, "test_acc", "Test Accuracy"), (1, "train_loss", "Train Loss")]:
            ax = axes[row][col]
            ax.plot(epx, results[("NoBN", lr)][metric], label="NoBN", color="steelblue")
            ax.plot(epx, results[("BN",   lr)][metric], label="BN",   color="darkorange")
            if row == 0:
                ax.set_title(f"LR = {lr}")
            if col == 0:
                ax.set_ylabel(ylabel)
            ax.set_xlabel("Epoch")
            ax.legend(fontsize=7)
            ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("figure_lr_curves.png", dpi=200)
    print("Saved: figure_lr_curves.png")

    return results


# -------------------------
# Experiment 2 — Activation
# -------------------------

def experiment_activation(train_loader, test_loader, device, epochs=8):
    """
    Compare Sigmoid vs ReLU activations, each with and without BN,
    at lr=0.5 (the challenging setting from checkpoint 2).
    """
    lr = 0.5
    configs = [
        ("NoBN + Sigmoid", False, "sigmoid"),
        ("BN + Sigmoid",   True,  "sigmoid"),
        ("NoBN + ReLU",    False, "relu"),
        ("BN + ReLU",      True,  "relu"),
    ]
    colors = ["steelblue", "darkorange", "mediumseagreen", "crimson"]
    results = {}

    for label, use_bn, act in configs:
        print(f"\n--- {label} | LR={lr} ---")
        results[label] = train_model(
            use_bn=use_bn, activation=act, lr=lr,
            train_loader=train_loader, test_loader=test_loader,
            epochs=epochs, device=device
        )

    epx = range(1, epochs + 1)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.suptitle("Activation Function Study: Sigmoid vs ReLU (LR=0.5, depth=6)", fontsize=13)

    for ax, metric, ylabel in zip(
        axes,
        ["test_acc", "train_loss"],
        ["Test Accuracy", "Train Loss"]
    ):
        for (label, _, _), color in zip(configs, colors):
            ax.plot(epx, results[label][metric], label=label, color=color)
        ax.set_xlabel("Epoch")
        ax.set_ylabel(ylabel)
        ax.set_title(ylabel + " over Epochs")
        ax.legend(fontsize=8)
        ax.grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig("figure_activation.png", dpi=200)
    print("Saved: figure_activation.png")

    return results


# -------------------------
# Main
# -------------------------

def main():
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print("Device:", device)

    tfm = transforms.ToTensor()
    train_ds = datasets.MNIST(root="./data", train=True,  download=True, transform=tfm)
    test_ds  = datasets.MNIST(root="./data", train=False, download=True, transform=tfm)

    train_loader = torch.utils.data.DataLoader(train_ds, batch_size=64, shuffle=True)
    test_loader  = torch.utils.data.DataLoader(test_ds,  batch_size=64, shuffle=False)

    print("\n" + "="*50)
    print("EXPERIMENT 1: Learning Rate Sweep")
    print("="*50)
    experiment_lr_sweep(train_loader, test_loader, device)

    print("\n" + "="*50)
    print("EXPERIMENT 2: Activation Function (Sigmoid vs ReLU)")
    print("="*50)
    experiment_activation(train_loader, test_loader, device)

    print("\nAll experiments complete.")


if __name__ == "__main__":
    main()