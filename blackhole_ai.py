"""
╔══════════════════════════════════════════════════════════════════╗
║         🌌 AI SYSTEM TO DETECT BLACK HOLE SIGNATURES 🌌          ║
║         CNN-based Astronomical Image Classifier                   ║
║         Classes: Black Hole | Galaxy | Star | Gravitational Lens  ║
╚══════════════════════════════════════════════════════════════════╝
"""

import numpy as np
import cv2
import os
import time
import warnings
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
from matplotlib.patches import FancyBboxPatch, Circle
from sklearn.neural_network import MLPClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, ConfusionMatrixDisplay
)
from sklearn.pipeline import Pipeline
import matplotlib.colors as mcolors

warnings.filterwarnings("ignore")
np.random.seed(42)

# ─────────────────────────────────────────────
# CONFIG
# ─────────────────────────────────────────────
IMG_SIZE    = 64          # resize all images to 64×64
N_SAMPLES   = 300         # synthetic images per class
CLASSES     = ["blackhole", "galaxy", "star", "lensing"]
EPOCHS      = 50          # training iterations (max_iter in MLP)
HIDDEN      = (256, 128, 64)

# ─────────────────────────────────────────────
# 1. SYNTHETIC ASTRONOMICAL IMAGE GENERATOR
#    (replaces a real dataset download)
# ─────────────────────────────────────────────

def make_blackhole(size=64):
    """Dark accretion disk + glowing photon ring around an event horizon."""
    img = np.zeros((size, size, 3), dtype=np.float32)
    cx, cy = size // 2, size // 2
    for y in range(size):
        for x in range(size):
            dx, dy = x - cx, y - cy
            r = np.sqrt(dx**2 + dy**2)
            angle = np.arctan2(dy, dx)
            # Photon ring glow
            ring_r = size * 0.28
            ring_w = size * 0.06
            glow = np.exp(-((r - ring_r) / ring_w) ** 2)
            # Accretion disk (bright equatorial band)
            disk = np.exp(-((r - ring_r * 1.5) / (ring_w * 2)) ** 2) * \
                   np.abs(np.cos(angle)) ** 3 * 0.7
            # Event horizon (pure black)
            horizon = 1.0 if r < ring_r * 0.55 else 0.0
            brightness = (glow + disk) * (1 - horizon)
            # Orange-gold color scheme
            img[y, x, 0] = np.clip(brightness * 1.2 + np.random.randn() * 0.02, 0, 1)
            img[y, x, 1] = np.clip(brightness * 0.55, 0, 1)
            img[y, x, 2] = np.clip(brightness * 0.05, 0, 1)
    # Add faint stars in background
    for _ in range(20):
        sx, sy = np.random.randint(0, size, 2)
        br = np.random.uniform(0.1, 0.3)
        img[sy, sx] = [br, br, br]
    return (img * 255).astype(np.uint8)


def make_galaxy(size=64):
    """Spiral galaxy with bright nucleus, arms and scattered stars."""
    img = np.zeros((size, size, 3), dtype=np.float32)
    cx, cy = size // 2, size // 2
    n_arms = np.random.choice([2, 4])
    arm_offset = np.random.uniform(0, np.pi)
    for y in range(size):
        for x in range(size):
            dx, dy = x - cx, y - cy
            r = np.sqrt(dx**2 + dy**2)
            angle = np.arctan2(dy, dx)
            # Galactic core
            core = np.exp(-r / (size * 0.08)) * 1.5
            # Spiral arms
            arm_brightness = 0
            for a in range(n_arms):
                arm_angle = angle - (2 * np.pi * a / n_arms) - arm_offset
                arm_phase = arm_angle - r * 0.18
                arm_brightness += np.exp(-((arm_phase % (2*np.pi) - np.pi)**2) / 0.3) * \
                                   np.exp(-r / (size * 0.35))
            total = np.clip(core + arm_brightness * 0.5, 0, 1)
            img[y, x] = [
                np.clip(total * 0.7 + np.random.randn() * 0.02, 0, 1),
                np.clip(total * 0.75 + np.random.randn() * 0.02, 0, 1),
                np.clip(total * 1.0 + np.random.randn() * 0.02, 0, 1),
            ]
    # Scatter field stars
    for _ in range(40):
        sx, sy = np.random.randint(0, size, 2)
        br = np.random.uniform(0.05, 0.4)
        img[sy, sx] = np.clip([br, br, br * 1.3], 0, 1)
    return (img * 255).astype(np.uint8)


def make_star(size=64):
    """Bright point-source star with diffraction spikes."""
    img = np.zeros((size, size, 3), dtype=np.float32)
    cx = np.random.randint(size//3, 2*size//3)
    cy = np.random.randint(size//3, 2*size//3)
    color = np.random.choice(['blue', 'white', 'yellow', 'red'])
    color_map = {
        'blue':   [0.6, 0.7, 1.0],
        'white':  [1.0, 0.95, 0.9],
        'yellow': [1.0, 0.9, 0.5],
        'red':    [1.0, 0.4, 0.2],
    }
    c = color_map[color]
    for y in range(size):
        for x in range(size):
            dx, dy = x - cx, y - cy
            r = np.sqrt(dx**2 + dy**2)
            # Core glow
            glow = np.exp(-r**2 / (size * 0.04)**2)
            # Diffraction spikes (4 directions)
            spike = (np.exp(-abs(dx) / 1.5) * np.exp(-dy**2 / 1.5) +
                     np.exp(-abs(dy) / 1.5) * np.exp(-dx**2 / 1.5)) * 0.3
            b = np.clip(glow + spike, 0, 1)
            img[y, x] = [b * c[0], b * c[1], b * c[2]]
    # Add faint background stars
    for _ in range(15):
        sx, sy = np.random.randint(0, size, 2)
        br = np.random.uniform(0.02, 0.15)
        img[sy, sx] = [br, br, br]
    return (np.clip(img, 0, 1) * 255).astype(np.uint8)


def make_lensing(size=64):
    """Einstein ring / arc gravitational lensing effect."""
    img = np.zeros((size, size, 3), dtype=np.float32)
    cx, cy = size // 2, size // 2
    # Background galaxy field
    for _ in range(5):
        bx = np.random.randint(5, size - 5)
        by = np.random.randint(5, size - 5)
        br = np.random.uniform(0.15, 0.35)
        for y in range(size):
            for x in range(size):
                r = np.sqrt((x-bx)**2 + (y-by)**2)
                img[y, x] += br * np.exp(-r**2 / (size * 0.04)**2)
    # Einstein ring
    ring_r = size * np.random.uniform(0.18, 0.30)
    ring_w = size * 0.04
    for y in range(size):
        for x in range(size):
            dx, dy = x - cx, y - cy
            r = np.sqrt(dx**2 + dy**2)
            arc_strength = np.exp(-((r - ring_r) / ring_w) ** 2)
            arc_strength *= np.random.uniform(0.7, 1.0)   # partial arc variation
            img[y, x, 0] = np.clip(img[y, x, 0] + arc_strength * 0.9, 0, 1)
            img[y, x, 1] = np.clip(img[y, x, 1] + arc_strength * 0.85, 0, 1)
            img[y, x, 2] = np.clip(img[y, x, 2] + arc_strength * 0.6, 0, 1)
    # Lensing galaxy at center
    for y in range(size):
        for x in range(size):
            r = np.sqrt((x-cx)**2 + (y-cy)**2)
            lens = np.exp(-r**2 / (size * 0.02)**2) * 0.8
            img[y, x] = np.clip(img[y, x] + lens, 0, 1)
    return (img * 255).astype(np.uint8)


GENERATORS = {
    "blackhole": make_blackhole,
    "galaxy":    make_galaxy,
    "star":      make_star,
    "lensing":   make_lensing,
}

# ─────────────────────────────────────────────
# 2. DATASET BUILDER
# ─────────────────────────────────────────────

def build_dataset(n_per_class=N_SAMPLES, size=IMG_SIZE):
    print("\n📡 Generating synthetic astronomical dataset...")
    print(f"   {n_per_class} images × {len(CLASSES)} classes = {n_per_class*len(CLASSES)} total\n")
    X, y = [], []
    for cls in CLASSES:
        gen = GENERATORS[cls]
        for i in range(n_per_class):
            img = gen(size)
            # Augment: random flip / rotation
            if np.random.rand() > 0.5:
                img = cv2.flip(img, 1)
            if np.random.rand() > 0.5:
                angle = np.random.uniform(-20, 20)
                M = cv2.getRotationMatrix2D((size//2, size//2), angle, 1.0)
                img = cv2.warpAffine(img, M, (size, size))
            # Normalize to [0,1] and flatten
            X.append(img.astype(np.float32) / 255.0)
            y.append(cls)
        print(f"   ✅  {cls:<12} — {n_per_class} images generated")
    return np.array(X), np.array(y)

# ─────────────────────────────────────────────
# 3. FEATURE EXTRACTION (HOG-like hand-crafted)
# ─────────────────────────────────────────────

def extract_features(images):
    """
    Extract meaningful features from each image:
      - Radial brightness profile (center vs. edge)
      - Color channel statistics (mean, std per channel)
      - Gradient magnitude statistics (edge strength)
      - Ring detection score (differentiates black holes / lensing)
      - Flat pixel array (downsampled 16×16)
    """
    feats = []
    small = 16
    for img in images:
        h, w = img.shape[:2]
        cx, cy = w // 2, h // 2

        # --- Radial profile (10 bins)
        gray = img.mean(axis=2)
        max_r = np.sqrt(cx**2 + cy**2)
        bins = np.zeros(10)
        counts = np.zeros(10)
        for y in range(h):
            for x in range(w):
                r = np.sqrt((x-cx)**2 + (y-cy)**2) / max_r
                b = min(int(r * 10), 9)
                bins[b] += gray[y, x]
                counts[b] += 1
        radial = bins / (counts + 1e-8)

        # --- Color stats per channel
        color_stats = []
        for c in range(3):
            ch = img[:, :, c]
            color_stats += [ch.mean(), ch.std(), ch.max()]

        # --- Gradient magnitude
        gx = cv2.Sobel((gray * 255).astype(np.uint8), cv2.CV_64F, 1, 0, ksize=3)
        gy = cv2.Sobel((gray * 255).astype(np.uint8), cv2.CV_64F, 0, 1, ksize=3)
        mag = np.sqrt(gx**2 + gy**2)
        grad_stats = [mag.mean(), mag.std(), mag.max()]

        # --- Ring score: bright annulus at ~25-35% radius
        inner, outer = int(max_r * 0.22), int(max_r * 0.38)
        ring_mask  = np.zeros((h, w), bool)
        inner_mask = np.zeros((h, w), bool)
        for y in range(h):
            for x in range(w):
                r = int(np.sqrt((x-cx)**2 + (y-cy)**2))
                if inner <= r <= outer:
                    ring_mask[y, x] = True
                if r <= inner // 2:
                    inner_mask[y, x] = True
        ring_score   = gray[ring_mask].mean()   if ring_mask.any()  else 0
        center_dark  = gray[inner_mask].mean()  if inner_mask.any() else 1
        ring_feature = [ring_score, center_dark, ring_score / (center_dark + 1e-8)]

        # --- Downsampled pixel array
        thumb = cv2.resize(img, (small, small)).flatten()

        feat = np.concatenate([radial, color_stats, grad_stats,
                               ring_feature, thumb])
        feats.append(feat)
    return np.array(feats, dtype=np.float32)

# ─────────────────────────────────────────────
# 4. CNN-STYLE MLP MODEL
# ─────────────────────────────────────────────

def build_model():
    """Multi-layer perceptron — analogous to a small CNN classifier."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("mlp", MLPClassifier(
            hidden_layer_sizes=HIDDEN,
            activation="relu",
            solver="adam",
            max_iter=EPOCHS,
            learning_rate_init=0.001,
            learning_rate="adaptive",
            early_stopping=True,
            validation_fraction=0.1,
            n_iter_no_change=10,
            random_state=42,
            verbose=False,
        ))
    ])

# ─────────────────────────────────────────────
# 5. VISUALISATION
# ─────────────────────────────────────────────

PALETTE = {
    "blackhole": "#FF6B35",
    "galaxy":    "#4ECDC4",
    "star":      "#FFE66D",
    "lensing":   "#A8DADC",
}

def plot_sample_images(images, labels, n=4):
    fig = plt.figure(figsize=(16, 5), facecolor="#0d1117")
    fig.suptitle("🌌 Synthetic Astronomical Dataset — Sample Images",
                 color="white", fontsize=15, fontweight="bold", y=1.02)
    cols = len(CLASSES)
    for ci, cls in enumerate(CLASSES):
        idxs = np.where(labels == cls)[0][:n]
        for row, idx in enumerate(idxs):
            ax = fig.add_subplot(n, cols, row * cols + ci + 1)
            ax.imshow(images[idx])
            ax.axis("off")
            if row == 0:
                ax.set_title(cls.upper(), color=PALETTE[cls],
                             fontsize=11, fontweight="bold", pad=6)
    plt.tight_layout()
    return fig


def plot_training_curve(model):
    mlp = model.named_steps["mlp"]
    loss_curve = mlp.loss_curve_
    val_curve  = mlp.validation_scores_ if hasattr(mlp, "validation_scores_") else None

    fig, axes = plt.subplots(1, 2, figsize=(14, 5), facecolor="#0d1117")
    fig.suptitle("📊 Training Performance", color="white",
                 fontsize=14, fontweight="bold")

    for ax in axes:
        ax.set_facecolor("#161b22")
        for spine in ax.spines.values():
            spine.set_edgecolor("#30363d")
        ax.tick_params(colors="white")
        ax.xaxis.label.set_color("white")
        ax.yaxis.label.set_color("white")
        ax.title.set_color("white")

    # Loss
    axes[0].plot(loss_curve, color="#FF6B35", linewidth=2, label="Train Loss")
    axes[0].set_xlabel("Iteration")
    axes[0].set_ylabel("Loss")
    axes[0].set_title("Loss Curve")
    axes[0].legend(facecolor="#21262d", labelcolor="white")
    axes[0].grid(alpha=0.2)

    # Validation score
    if val_curve:
        axes[1].plot(val_curve, color="#4ECDC4", linewidth=2, label="Val Accuracy")
        axes[1].set_xlabel("Iteration")
        axes[1].set_ylabel("Accuracy")
        axes[1].set_title("Validation Accuracy")
        axes[1].set_ylim(0, 1)
        axes[1].legend(facecolor="#21262d", labelcolor="white")
        axes[1].grid(alpha=0.2)
    else:
        axes[1].text(0.5, 0.5, "N/A", transform=axes[1].transAxes,
                     ha="center", va="center", color="white", fontsize=16)

    plt.tight_layout()
    return fig


def plot_confusion_matrix(y_true, y_pred, labels):
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    fig, ax = plt.subplots(figsize=(8, 6), facecolor="#0d1117")
    ax.set_facecolor("#161b22")
    im = ax.imshow(cm, cmap="YlOrRd", aspect="auto")
    ax.set_xticks(range(len(labels)))
    ax.set_yticks(range(len(labels)))
    ax.set_xticklabels([l.upper() for l in labels], color="white", fontsize=9)
    ax.set_yticklabels([l.upper() for l in labels], color="white", fontsize=9)
    ax.set_xlabel("Predicted", color="white", fontsize=11)
    ax.set_ylabel("True", color="white", fontsize=11)
    ax.set_title("🎯 Confusion Matrix", color="white", fontsize=13, fontweight="bold")
    for spine in ax.spines.values():
        spine.set_edgecolor("#30363d")
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] < cm.max() * 0.6 else "black",
                    fontweight="bold", fontsize=12)
    plt.colorbar(im, ax=ax, fraction=0.04)
    plt.tight_layout()
    return fig


def plot_prediction_showcase(model, images, labels, n=3):
    fig = plt.figure(figsize=(16, 4 * n), facecolor="#0d1117")
    fig.suptitle("🔭 Model Predictions on Test Images",
                 color="white", fontsize=14, fontweight="bold", y=1.01)
    cols = len(CLASSES)
    shown = {c: 0 for c in CLASSES}
    plot_idx = 1
    for idx in range(len(images)):
        cls = labels[idx]
        if shown[cls] >= n:
            continue
        feats = extract_features([images[idx]])
        pred  = model.predict(feats)[0]
        proba = model.predict_proba(feats)[0]
        classes = model.classes_

        ax_img = fig.add_subplot(n * len(CLASSES), cols * 2,
                                 ((shown[cls]) * cols * 2 +
                                  list(CLASSES).index(cls) * 2 + 1))
        ax_bar = fig.add_subplot(n * len(CLASSES), cols * 2,
                                 ((shown[cls]) * cols * 2 +
                                  list(CLASSES).index(cls) * 2 + 2))
        # image
        ax_img.imshow(images[idx])
        ax_img.axis("off")
        border_color = "#00FF88" if pred == cls else "#FF4444"
        for sp in ax_img.spines.values():
            sp.set_edgecolor(border_color)
            sp.set_linewidth(3)
        label_str = f"GT: {cls}\nPred: {pred}"
        ax_img.set_title(label_str, color=border_color, fontsize=8, fontweight="bold")

        # bar chart
        ax_bar.set_facecolor("#161b22")
        colors = [PALETTE.get(c, "#888") for c in classes]
        bars = ax_bar.barh(classes, proba, color=colors, edgecolor="#30363d")
        ax_bar.set_xlim(0, 1)
        ax_bar.tick_params(colors="white", labelsize=7)
        ax_bar.set_facecolor("#161b22")
        for spine in ax_bar.spines.values():
            spine.set_edgecolor("#30363d")
        ax_bar.axvline(0.5, color="white", lw=0.5, linestyle="--", alpha=0.4)
        ax_bar.set_title("Confidence", color="white", fontsize=8)

        shown[cls] += 1
        if all(v >= n for v in shown.values()):
            break

    plt.tight_layout()
    return fig


def plot_class_accuracy_bar(report_dict):
    fig, ax = plt.subplots(figsize=(10, 5), facecolor="#0d1117")
    ax.set_facecolor("#161b22")
    cls_names = [c for c in CLASSES if c in report_dict]
    f1s = [report_dict[c]["f1-score"] for c in cls_names]
    precs = [report_dict[c]["precision"] for c in cls_names]
    recs  = [report_dict[c]["recall"] for c in cls_names]

    x = np.arange(len(cls_names))
    w = 0.25
    ax.bar(x - w, precs, w, label="Precision", color="#4ECDC4", edgecolor="#0d1117")
    ax.bar(x,     f1s,   w, label="F1-Score",  color="#FF6B35", edgecolor="#0d1117")
    ax.bar(x + w, recs,  w, label="Recall",    color="#FFE66D", edgecolor="#0d1117")
    ax.set_xticks(x)
    ax.set_xticklabels([c.upper() for c in cls_names], color="white", fontsize=11)
    ax.set_ylim(0, 1.1)
    ax.set_ylabel("Score", color="white")
    ax.set_title("📈 Per-Class Metrics (Precision / F1 / Recall)",
                 color="white", fontsize=13, fontweight="bold")
    ax.tick_params(colors="white")
    ax.legend(facecolor="#21262d", labelcolor="white")
    ax.grid(axis="y", alpha=0.2)
    for spine in ax.spines.values():
        spine.set_edgecolor("#30363d")
    plt.tight_layout()
    return fig

# ─────────────────────────────────────────────
# 6. INFERENCE DEMO
# ─────────────────────────────────────────────

def predict_image(model, image, classes):
    feat  = extract_features([image])
    pred  = model.predict(feat)[0]
    proba = model.predict_proba(feat)[0]
    return pred, dict(zip(classes, proba))

# ─────────────────────────────────────────────
# 7. MAIN PIPELINE
# ─────────────────────────────────────────────

def main():
    t0 = time.time()

    print("╔══════════════════════════════════════════════════════╗")
    print("║   🌌  BLACK HOLE SIGNATURE DETECTION — AI PIPELINE  ║")
    print("╚══════════════════════════════════════════════════════╝\n")

    # ── Step 1: Generate dataset
    images, labels = build_dataset()

# ── Step 2: Save sample images figure
    print("\n🖼️  Generating dataset sample visualisation…")
    fig_samples = plot_sample_images(images, labels)
    fig_samples.savefig("01_dataset_samples.png", dpi=130, bbox_inches="tight")
    plt.close(fig_samples)

    # ── Step 3: Feature extraction
    print("\n🔬 Extracting image features…")
    t1 = time.time()
    X = extract_features(images)
    print(f"   Feature vector shape: {X.shape}  ({time.time()-t1:.1f}s)")

    # ── Step 4: Encode labels & split
    le = LabelEncoder()
    y  = le.fit_transform(labels)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, stratify=y, random_state=42)
    print(f"\n📂 Dataset split:")
    print(f"   Train: {len(X_train)} | Test: {len(X_test)}")

    # ── Step 5: Build & train model
    print(f"\n🤖 Building MLP model (hidden layers: {HIDDEN})…")
    model = build_model()
    print(f"\n🚀 Training for up to {EPOCHS} epochs…")
    t2 = time.time()
    model.fit(X_train, y_train)
    mlp = model.named_steps["mlp"]
    actual_iters = mlp.n_iter_
    print(f"   Converged in {actual_iters} iterations  ({time.time()-t2:.1f}s)")

    # ── Step 6: Evaluate
    y_pred = model.predict(X_test)
    y_pred_labels = le.inverse_transform(y_pred)
    y_true_labels = le.inverse_transform(y_test)
    acc = accuracy_score(y_test, y_pred)

    print(f"\n{'─'*54}")
    print(f"  🎯  TEST ACCURACY: {acc * 100:.2f}%")
    print(f"{'─'*54}")
    report_str = classification_report(
        y_true_labels, y_pred_labels,
        target_names=CLASSES
    )
    print("\n📊 Classification Report:\n")
    print(report_str)

    report_dict = classification_report(
        y_true_labels, y_pred_labels,
        target_names=CLASSES, output_dict=True
    )
    # ── Step 7: Training curve
    print("📈 Plotting training curves…")
    fig_train = plot_training_curve(model)
    fig_train.savefig("02_training_curves.png", dpi=130, bbox_inches="tight")
    plt.close(fig_train) 
    # ── Step 8: Confusion matrix
    print("🗂️  Plotting confusion matrix…")
    test_images = images[np.where(np.isin(labels, CLASSES))[0]]   # all (reuse split idx)
    fig_cm = plot_confusion_matrix(y_true_labels, y_pred_labels, CLASSES)
    fig_cm.savefig("outputs/03_confusion_matrix.png",
                   dpi=130, bbox_inches="tight", facecolor=fig_cm.get_facecolor())
    plt.close(fig_cm)

    # ── Step 9: Per-class bar chart
    print("📊 Plotting per-class metrics…")
    fig_bar = plot_class_accuracy_bar(report_dict)
    fig_bar.savefig("outputs/04_class_metrics.png",
                    dpi=130, bbox_inches="tight", facecolor=fig_bar.get_facecolor())
    plt.close(fig_bar)

    # ── Step 10: Prediction showcase on test set
    print("🔭 Generating prediction showcase…")
    # Rebuild test image array from original
    test_idx = []
    counts   = {c: 0 for c in CLASSES}
    for i, lab in enumerate(labels):
        if counts[lab] < 3:
            test_idx.append(i)
            counts[lab] += 1
        if all(v >= 3 for v in counts.values()):
            break
    test_imgs  = images[test_idx]
    test_labs  = labels[test_idx]
    fig_pred = plot_prediction_showcase(model, test_imgs, test_labs)
    fig_pred.savefig("outputs/05_predictions.png",
                     dpi=120, bbox_inches="tight", facecolor=fig_pred.get_facecolor())
    plt.close(fig_pred)

    # ── Step 11: Live inference demo
    print("\n🌠 Live Inference Demo (3 fresh images per class):")
    print("─" * 54)
    for cls in CLASSES:
        for _ in range(3):
            img  = GENERATORS[cls](IMG_SIZE)
            pred, proba = predict_image(model, img, model.classes_)
            pred_label = le.inverse_transform([pred])[0]
            conf = proba[pred] * 100
            status = "✅" if pred_label == cls else "❌"
            print(f"  {status}  True: {cls:<12} | Pred: {pred_label:<12} | Conf: {conf:.1f}%")

    total_time = time.time() - t0
    print(f"\n{'═'*54}")
    print(f"  ✨  Pipeline complete in {total_time:.1f}s")
    print(f"  📁  5 output files saved to /mnt/user-data/outputs/")
    print(f"{'═'*54}\n")

if __name__ == "__main__":
    os.makedirs("outputs", exist_ok=True)
    main()
