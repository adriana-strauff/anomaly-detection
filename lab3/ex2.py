
import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import make_blobs

from pyod.models.iforest import IForest
from pyod.models.dif import DIF
from pyod.models.loda import LODA

from utils import create_directory, save_plot


# 1. Configuration

np.random.seed(42)

OUTPUT_DIR = "results/ex2"
create_directory(OUTPUT_DIR)

CONTAMINATION = 0.02

N_TRAIN = 1000
N_TEST = 1000

DIF_HIDDEN_LAYERS = [
    [32, 16],
    [64, 32],
    [128, 64]
]

LODA_BIN_VALUES = [5, 10, 20, 50]


# 2. Generate datasets

def generate_dataset_2d():

    X_train, _ = make_blobs(
        n_samples=N_TRAIN,
        centers=[
            [10, 0],
            [0, 10]
        ],
        cluster_std=1,
        n_features=2,
        random_state=42
    )

    X_test = np.random.uniform(
        low=-10,
        high=20,
        size=(N_TEST, 2)
    )

    return X_train, X_test


def generate_dataset_3d():

    X_train, _ = make_blobs(
        n_samples=N_TRAIN,
        centers=[
            [0, 10, 0],
            [10, 0, 10]
        ],
        cluster_std=1,
        n_features=3,
        random_state=42
    )

    X_test = np.random.uniform(
        low=-10,
        high=20,
        size=(N_TEST, 3)
    )

    return X_train, X_test


# 3. Train the three models

def train_models(X_train, X_test):

    models = {
        "IForest": IForest(
            contamination=CONTAMINATION,
            random_state=42
        ),

        "DIF": DIF(
            contamination=CONTAMINATION,
            hidden_neurons=[64, 32],
            representation_dim=20,
            n_estimators=6,
            random_state=42
        ),

        "LODA": LODA(
            contamination=CONTAMINATION,
            n_bins=10,
            n_random_cuts=100,
            random_state=42
        )
    }

    scores = {}

    for name, model in models.items():

        print(f"Training {name}...")

        model.fit(X_train)

        scores[name] = model.decision_function(X_test)

    return models, scores


# 4. Plot 2D anomaly score maps

def plot_2d_results(X_test, scores, filename):

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(18, 5)
    )

    for ax, (name, model_scores) in zip(
        axes,
        scores.items()
    ):

        scatter = ax.scatter(
            X_test[:, 0],
            X_test[:, 1],
            c=model_scores,
            cmap="coolwarm",
            s=15
        )

        ax.set_title(name)
        ax.set_xlabel("X1")
        ax.set_ylabel("X2")

        fig.colorbar(
            scatter,
            ax=ax,
            label="Anomaly Score"
        )

    plt.tight_layout()
    save_plot(fig, filename)


# 5. Plot 3D anomaly score maps

def plot_3d_results(X_test, scores, filename):

    fig = plt.figure(figsize=(18, 6))

    for i, (name, model_scores) in enumerate(
        scores.items()
    ):

        ax = fig.add_subplot(
            1,
            3,
            i + 1,
            projection="3d"
        )

        scatter = ax.scatter(
            X_test[:, 0],
            X_test[:, 1],
            X_test[:, 2],
            c=model_scores,
            cmap="coolwarm",
            s=12
        )

        ax.set_title(name)
        ax.set_xlabel("X1")
        ax.set_ylabel("X2")
        ax.set_zlabel("X3")

        fig.colorbar(
            scatter,
            ax=ax,
            shrink=0.6,
            label="Anomaly Score"
        )

    plt.tight_layout()
    save_plot(fig, filename)


# 6. Experiment with DIF hidden layers

def experiment_dif(X_train, X_test):

    fig, axes = plt.subplots(
        1,
        3,
        figsize=(18, 5)
    )

    for ax, hidden_layers in zip(
        axes,
        DIF_HIDDEN_LAYERS
    ):

        print(f"Training DIF with {hidden_layers}")

        model = DIF(
            contamination=CONTAMINATION,
            hidden_neurons=hidden_layers,
            representation_dim=20,
            n_estimators=6,
            random_state=42
        )

        model.fit(X_train)

        scores = model.decision_function(X_test)

        scatter = ax.scatter(
            X_test[:, 0],
            X_test[:, 1],
            c=scores,
            cmap="coolwarm",
            s=15
        )

        ax.set_title(f"DIF - {hidden_layers}")
        ax.set_xlabel("X1")
        ax.set_ylabel("X2")

        fig.colorbar(scatter, ax=ax)

    plt.tight_layout()

    save_plot(
        fig,
        f"{OUTPUT_DIR}/dif_hidden_layers.png"
    )


# 7. Experiment with LODA bins

def experiment_loda(X_train, X_test):

    fig, axes = plt.subplots(
        2,
        2,
        figsize=(12, 10)
    )

    for ax, n_bins in zip(
        axes.ravel(),
        LODA_BIN_VALUES
    ):

        print(f"Training LODA with {n_bins} bins")

        model = LODA(
            contamination=CONTAMINATION,
            n_bins=n_bins,
            n_random_cuts=100,
            random_state=42
        )

        model.fit(X_train)

        scores = model.decision_function(X_test)

        scatter = ax.scatter(
            X_test[:, 0],
            X_test[:, 1],
            c=scores,
            cmap="coolwarm",
            s=15
        )

        ax.set_title(f"LODA - {n_bins} bins")
        ax.set_xlabel("X1")
        ax.set_ylabel("X2")

        fig.colorbar(scatter, ax=ax)

    plt.tight_layout()

    save_plot(
        fig,
        f"{OUTPUT_DIR}/loda_bin_comparison.png"
    )


# 8. Run 2D experiment

print("\n========== 2D EXPERIMENT ==========\n")

X_train_2d, X_test_2d = generate_dataset_2d()

fig, ax = plt.subplots(figsize=(7, 6))

ax.scatter(
    X_train_2d[:, 0],
    X_train_2d[:, 1],
    s=15
)

ax.set_title("2D Training Dataset")
ax.set_xlabel("X1")
ax.set_ylabel("X2")
ax.grid()

save_plot(
    fig,
    f"{OUTPUT_DIR}/training_2d.png"
)

models_2d, scores_2d = train_models(
    X_train_2d,
    X_test_2d
)

plot_2d_results(
    X_test_2d,
    scores_2d,
    f"{OUTPUT_DIR}/comparison_2d.png"
)

experiment_dif(
    X_train_2d,
    X_test_2d
)

experiment_loda(
    X_train_2d,
    X_test_2d
)


# 9. Run 3D experiment

print("\n========== 3D EXPERIMENT ==========\n")

X_train_3d, X_test_3d = generate_dataset_3d()

fig = plt.figure(figsize=(8, 6))

ax = fig.add_subplot(111, projection="3d")

ax.scatter(
    X_train_3d[:, 0],
    X_train_3d[:, 1],
    X_train_3d[:, 2],
    s=15
)

ax.set_title("3D Training Dataset")
ax.set_xlabel("X1")
ax.set_ylabel("X2")
ax.set_zlabel("X3")

save_plot(
    fig,
    f"{OUTPUT_DIR}/training_3d.png"
)

models_3d, scores_3d = train_models(
    X_train_3d,
    X_test_3d
)

plot_3d_results(
    X_test_3d,
    scores_3d,
    f"{OUTPUT_DIR}/comparison_3d.png"
)

print(f"All plots saved in {OUTPUT_DIR}/")
