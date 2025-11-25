# train_utils.py
import os
import time
import datetime
from typing import Tuple, Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms
import matplotlib.pyplot as plt

from config import ExperimentConfig
from models import Perceptron, MLP3


# ------------------------
#  Random seed utilities
# ------------------------
def set_random_seed_from_time() -> int:
    """Use current time as a 'random' seed, return the seed for logging."""
    seed = int(time.time())
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    return seed


# ------------------------
#  Data loading
# ------------------------
def create_dataloaders(cfg: ExperimentConfig):
    transform = transforms.Compose([
        transforms.Grayscale(num_output_channels=1),
        transforms.Resize((cfg.img_size, cfg.img_size)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.5], std=[0.5]),
    ])

    basic_root = os.path.join(cfg.data_root, "BasicShapes")
    geom_root  = os.path.join(cfg.data_root, "GeomShapes")

    basic_train = datasets.ImageFolder(
        root=os.path.join(basic_root, "train"),
        transform=transform
    )
    geom_train = datasets.ImageFolder(
        root=os.path.join(geom_root, "train"),
        transform=transform
    )
    geom_val = datasets.ImageFolder(
        root=os.path.join(geom_root, "val"),
        transform=transform
    )
    geom_test = datasets.ImageFolder(
        root=os.path.join(geom_root, "test"),
        transform=transform
    )

    basic_train_loader = DataLoader(
        basic_train, batch_size=cfg.batch_size,
        shuffle=True, num_workers=cfg.num_workers, pin_memory=True
    )
    geom_train_loader = DataLoader(
        geom_train, batch_size=cfg.batch_size,
        shuffle=True, num_workers=cfg.num_workers, pin_memory=True
    )
    geom_val_loader = DataLoader(
        geom_val, batch_size=cfg.batch_size,
        shuffle=False, num_workers=cfg.num_workers, pin_memory=True
    )
    geom_test_loader = DataLoader(
        geom_test, batch_size=cfg.batch_size,
        shuffle=False, num_workers=cfg.num_workers, pin_memory=True
    )

    class_names = geom_train.classes
    num_classes = len(class_names)

    return (basic_train_loader,
            geom_train_loader,
            geom_val_loader,
            geom_test_loader,
            num_classes,
            class_names)


# ------------------------
#  Model factory
# ------------------------
def create_model(cfg: ExperimentConfig, in_dim: int, num_classes: int):
    if cfg.model_type.lower() == "perceptron":
        return Perceptron(in_dim=in_dim, n_classes=num_classes)
    elif cfg.model_type.lower() == "mlp3":
        return MLP3(
            in_dim=in_dim,
            n_classes=num_classes,
            hidden_size=cfg.hidden_size,
            num_hidden_layers=cfg.num_hidden_layers,
        )
    else:
        raise ValueError(f"Unknown model_type: {cfg.model_type}")


# ------------------------
#  Optimizer factory
# ------------------------
def create_optimizer(cfg: ExperimentConfig, params):
    opt_name = cfg.optimizer.lower()
    if opt_name == "adam":
        return torch.optim.Adam(params, lr=cfg.learning_rate)
    elif opt_name == "sgd":
        return torch.optim.SGD(params, lr=cfg.learning_rate, momentum=0.9)
    elif opt_name == "adamw":
        return torch.optim.AdamW(params, lr=cfg.learning_rate)
    else:
        raise ValueError(f"Unknown optimizer: {cfg.optimizer}")


# ------------------------
#  Train / eval one epoch
# ------------------------
def train_one_epoch(model, loader, optimizer, device) -> Tuple[float, float]:
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for x, y in loader:
        x, y = x.to(device), y.to(device)

        optimizer.zero_grad()
        logits = model(x)
        loss = F.cross_entropy(logits, y)
        loss.backward()
        optimizer.step()

        total_loss += loss.item() * x.size(0)
        preds = logits.argmax(dim=1)
        total_correct += (preds == y).sum().item()
        total_samples += x.size(0)

    avg_loss = total_loss / total_samples
    avg_acc  = total_correct / total_samples
    return avg_loss, avg_acc


def evaluate(model, loader, device) -> Tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss = F.cross_entropy(logits, y)

            total_loss += loss.item() * x.size(0)
            preds = logits.argmax(dim=1)
            total_correct += (preds == y).sum().item()
            total_samples += x.size(0)

    avg_loss = total_loss / total_samples
    avg_acc  = total_correct / total_samples
    return avg_loss, avg_acc


# ------------------------
#  Training with schedule (for ONE regime)
# ------------------------
def train_with_schedule(
    cfg: ExperimentConfig,
    model: torch.nn.Module,
    basic_train_loader: DataLoader,
    geom_train_loader: DataLoader,
    geom_val_loader: DataLoader,
    geom_test_loader: DataLoader,
    device: torch.device,
    regime: str,
) -> Tuple[Dict[str, List[float]], float, float]:
    """
    Train for cfg.epochs for a single regime.
    Returns (history, final_val_acc, final_test_acc).
    """
    regime = regime.lower()
    model = model.to(device)
    optimizer = create_optimizer(cfg, model.parameters())

    history = {
        "train_loss": [],
        "train_acc": [],
        "val_loss": [],
        "val_acc": [],
    }

    for epoch in range(cfg.epochs):
        if regime == "baseline":
            train_loader = geom_train_loader
        elif regime == "curriculum":  # easy -> hard
            train_loader = (
                basic_train_loader if epoch < cfg.switch_epoch else geom_train_loader
            )
        elif regime == "anti":        # hard -> easy
            train_loader = (
                geom_train_loader if epoch < cfg.switch_epoch else basic_train_loader
            )
        else:
            raise ValueError(f"Unknown regime: {regime}")

        train_loss, train_acc = train_one_epoch(model, train_loader, optimizer, device)
        val_loss, val_acc = evaluate(model, geom_val_loader, device)

        history["train_loss"].append(train_loss)
        history["train_acc"].append(train_acc)
        history["val_loss"].append(val_loss)
        history["val_acc"].append(val_acc)

        if (epoch == 0) or ((epoch + 1) % 5 == 0):
            print(f"[{regime.upper()}] Epoch {epoch+1:02d}/{cfg.epochs:02d} "
                  f"train acc {train_acc*100:5.1f}% | val acc {val_acc*100:5.1f}%")

    test_loss, test_acc = evaluate(model, geom_test_loader, device)
    print(f"[{regime.upper()}] FINAL TEST on GeomShapes: "
          f"loss {test_loss:.4f}, acc {test_acc*100:.2f}%")

    return history, history["val_acc"][-1], test_acc


# ------------------------
#  Output helpers
# ------------------------
def make_experiment_root(cfg: ExperimentConfig, seed: int) -> str:
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    exp_name = f"{cfg.model_type}_lr{cfg.learning_rate}_hs{cfg.hidden_size}_nh{cfg.num_hidden_layers}_seed{seed}_{ts}"
    exp_root = os.path.join(cfg.output_root, exp_name)
    os.makedirs(exp_root, exist_ok=True)
    return exp_root


def make_run_dir_for_regime(exp_root: str, regime: str) -> str:
    run_dir = os.path.join(exp_root, f"regime_{regime.lower()}")
    os.makedirs(run_dir, exist_ok=True)
    return run_dir


def plot_history(history: Dict[str, List[float]], run_dir: str):
    epochs = range(1, len(history["train_loss"]) + 1)

    # Loss curves
    plt.figure()
    plt.plot(epochs, history["train_loss"], label="train_loss")
    plt.plot(epochs, history["val_loss"], label="val_loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Loss vs Epoch")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(run_dir, "loss_curves.png"))
    plt.close()

    # Accuracy curves
    plt.figure()
    plt.plot(epochs, history["train_acc"], label="train_acc")
    plt.plot(epochs, history["val_acc"], label="val_acc")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy")
    plt.title("Accuracy vs Epoch")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(run_dir, "accuracy_curves.png"))
    plt.close()


def write_log(
    cfg: ExperimentConfig,
    seed: int,
    run_dir: str,
    regime: str,
    history: Dict[str, List[float]],
    final_val_acc: float,
    final_test_acc: float,
):
    ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
    log_path = os.path.join(run_dir, f"log_{regime.lower()}_{ts}.txt")
    with open(log_path, "w") as f:
        f.write("=== Experiment Config ===\n")
        for field_name, value in cfg.__dict__.items():
            f.write(f"{field_name}: {value}\n")
        f.write(f"regime_used: {regime}\n")
        f.write(f"random_seed: {seed}\n\n")

        f.write("=== Training History ===\n")
        for i, (tr_l, tr_a, vl_l, vl_a) in enumerate(
            zip(history["train_loss"], history["train_acc"],
                history["val_loss"], history["val_acc"])
        ):
            f.write(
                f"Epoch {i+1:03d}: "
                f"train_loss={tr_l:.4f}, train_acc={tr_a:.4f}, "
                f"val_loss={vl_l:.4f}, val_acc={vl_a:.4f}\n"
            )

        f.write("\n=== Final Metrics ===\n")
        f.write(f"final_val_acc:  {final_val_acc:.4f}\n")
        f.write(f"final_test_acc: {final_test_acc:.4f}\n")

    print(f"Log written to: {log_path}")


# ------------------------
#  Comparison plot
# ------------------------
def plot_comparison(histories_by_regime: Dict[str, Dict[str, List[float]]],
                    exp_root: str):
    """
    histories_by_regime: dict[regime] = history dict
    Creates combined plots comparing regimes.
    """
    plt.figure()
    for regime, hist in histories_by_regime.items():
        epochs = range(1, len(hist["val_acc"]) + 1)
        plt.plot(epochs, hist["val_acc"], label=f"{regime}_val_acc")
    plt.xlabel("Epoch")
    plt.ylabel("Validation Accuracy")
    plt.title("Validation Accuracy vs Epoch for different regimes")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(exp_root, "val_acc_comparison.png"))
    plt.close()

    plt.figure()
    for regime, hist in histories_by_regime.items():
        epochs = range(1, len(hist["val_loss"]) + 1)
        plt.plot(epochs, hist["val_loss"], label=f"{regime}_val_loss")
    plt.xlabel("Epoch")
    plt.ylabel("Validation Loss")
    plt.title("Validation Loss vs Epoch for different regimes")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(exp_root, "val_loss_comparison.png"))
    plt.close()
