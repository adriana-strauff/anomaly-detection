import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import make_blobs

from utils import (
    create_directory,
    save_plot,
    build_histograms,
    calculate_loda_scores
)


# 1. Configuration

np.random.seed(42)

OUTPUT_DIR = "results/ex1"
create_directory(OUTPUT_DIR)

N_TRAIN = 500
N_TEST = 500
N_PROJECTIONS = 5

BIN_VALUES = [5, 10, 20, 50]

HIST_RANGE = (-5, 5)


# 2. Generate training data

X_train, _ = make_blobs(
    n_samples=N_TRAIN,
    n_features=2,
    centers=[[0, 0]],
    cluster_std=1,
    random_state=42
)

fig, ax = plt.subplots(figsize=(7, 5))

ax.scatter(
    X_train[:, 0],
    X_train[:, 1],
    s=15
)

ax.set_title("Training Data - Standard Normal")
ax.set_xlabel("X1")
ax.set_ylabel("X2")
ax.grid()

save_plot(fig, f"{OUTPUT_DIR}/training_data.png")


# 3. Generate random projections

projections = np.random.multivariate_normal(
    mean=[0, 0],
    cov=np.eye(2),
    size=N_PROJECTIONS
)

# Normalize projection vectors to unit length
projections /= np.linalg.norm(
    projections,
    axis=1,
    keepdims=True
)

print("Random projection vectors:")
print(projections)


# 4. Generate test data

X_test = np.random.uniform(
    low=-3,
    high=3,
    size=(N_TEST, 2)
)


# 5. Calculate scores using 20 bins

histograms = build_histograms(
    X_train,
    projections,
    n_bins=20,
    hist_range=HIST_RANGE
)

scores = calculate_loda_scores(
    X_test,
    histograms
)

fig, ax = plt.subplots(figsize=(8, 6))

scatter = ax.scatter(
    X_test[:, 0],
    X_test[:, 1],
    c=scores,
    cmap="viridis",
    s=25
)

fig.colorbar(
    scatter,
    ax=ax,
    label="Mean Histogram Probability"
)

ax.set_title("Simplified LODA - 20 Bins")
ax.set_xlabel("X1")
ax.set_ylabel("X2")
ax.grid()

save_plot(fig, f"{OUTPUT_DIR}/loda_20_bins.png")


# 6. Compare different numbers of bins

fig, axes = plt.subplots(
    2,
    2,
    figsize=(12, 10)
)

for ax, n_bins in zip(axes.ravel(), BIN_VALUES):

    histograms = build_histograms(
        X_train,
        projections,
        n_bins=n_bins,
        hist_range=HIST_RANGE
    )

    scores = calculate_loda_scores(
        X_test,
        histograms
    )

    scatter = ax.scatter(
        X_test[:, 0],
        X_test[:, 1],
        c=scores,
        cmap="viridis",
        s=20
    )

    ax.set_title(f"LODA - {n_bins} bins")
    ax.set_xlabel("X1")
    ax.set_ylabel("X2")
    ax.grid()

    fig.colorbar(
        scatter,
        ax=ax,
        label="Mean Probability"
    )

plt.tight_layout()

save_plot(
    fig,
    f"{OUTPUT_DIR}/loda_bin_comparison.png"
)


# 7. Print score statistics

print("Number of training samples:", len(X_train))
print("Number of test samples:", len(X_test))
print("Number of projections:", N_PROJECTIONS)

print("\nScore statistics:")
print("Minimum:", np.min(scores))
print("Maximum:", np.max(scores))
print("Mean:", np.mean(scores))

print(f"\nPlots saved in {OUTPUT_DIR}/")
