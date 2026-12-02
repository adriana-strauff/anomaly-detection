import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from scipy.io import loadmat

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    balanced_accuracy_score,
    roc_auc_score
)

from pyod.models.iforest import IForest
from pyod.models.loda import LODA
from pyod.models.dif import DIF

from pyod.utils.utility import standardizer

from utils import create_directory, save_plot


# 1. Configuration

DATA_PATH = "data/shuttle.mat"
OUTPUT_DIR = "results/ex3"

N_SPLITS = 10
TEST_SIZE = 0.40

N_BINS = 10
N_RANDOM_CUTS = 100

DIF_HIDDEN_NEURONS = [64, 32]
DIF_REPRESENTATION_DIM = 20
DIF_N_ESTIMATORS = 6

create_directory(OUTPUT_DIR)


# 2. Load Shuttle dataset

data = loadmat(DATA_PATH)

print("Variables in MATLAB file:")
print(data.keys())

X = data["X"]
y = data["y"].ravel()

# ODDS Shuttle convention:
# 0 = normal
# 1 = anomaly

X = np.asarray(X, dtype=float)

# Convert labels to binary 0/1 if necessary
unique_labels = np.unique(y)

if set(unique_labels).issubset({0, 1}):
    y = y.astype(int)
elif set(unique_labels).issubset({-1, 1}):
    y = (y == -1).astype(int)
else:
    raise ValueError(
        f"Unexpected labels: {unique_labels}. "
        "Check the dataset's label convention."
    )

print("\nDataset information:")
print("Features shape:", X.shape)
print("Labels shape:", y.shape)
print("Normal samples:", np.sum(y == 0))
print("Anomalous samples:", np.sum(y == 1))

print(
    "Anomaly percentage:",
    100 * np.mean(y == 1),
    "%"
)


# 3. Initialize result storage

results = {
    "IForest": {
        "BA": [],
        "ROC_AUC": []
    },

    "LODA": {
        "BA": [],
        "ROC_AUC": []
    },

    "DIF": {
        "BA": [],
        "ROC_AUC": []
    }
}


# 4. Run 10 train-test splits

for seed in range(N_SPLITS):

    print(f"Split {seed + 1}/{N_SPLITS}")

    # Split the dataset

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=seed,
        stratify=y
    )

    # Normalize data

    X_train_norm, X_test_norm = standardizer(
        X_train,
        X_test
    )

    # Use training anomaly proportion as contamination
    contamination = float(np.mean(y_train))

    print("Training samples:", len(X_train))
    print("Testing samples:", len(X_test))
    print("Contamination:", contamination)

    # 5. Isolation Forest

    model_iforest = IForest(
        contamination=contamination,
        random_state=seed
    )

    model_iforest.fit(X_train_norm)

    scores_iforest = model_iforest.decision_function(
        X_test_norm
    )

    predictions_iforest = model_iforest.predict(
        X_test_norm
    )

    ba_iforest = balanced_accuracy_score(
        y_test,
        predictions_iforest
    )

    auc_iforest = roc_auc_score(
        y_test,
        scores_iforest
    )

    results["IForest"]["BA"].append(ba_iforest)
    results["IForest"]["ROC_AUC"].append(auc_iforest)

    # 6. LODA

    model_loda = LODA(
        contamination=contamination,
        n_bins=N_BINS,
        n_random_cuts=N_RANDOM_CUTS
    )

    model_loda.fit(X_train_norm)

    scores_loda = model_loda.decision_function(
        X_test_norm
    )

    predictions_loda = model_loda.predict(
        X_test_norm
    )

    ba_loda = balanced_accuracy_score(
        y_test,
        predictions_loda
    )

    auc_loda = roc_auc_score(
        y_test,
        scores_loda
    )

    results["LODA"]["BA"].append(ba_loda)
    results["LODA"]["ROC_AUC"].append(auc_loda)

    # 7. Deep Isolation Forest

    model_dif = DIF(
        contamination=contamination,
        hidden_neurons=DIF_HIDDEN_NEURONS,
        representation_dim=DIF_REPRESENTATION_DIM,
        n_estimators=DIF_N_ESTIMATORS,
        random_state=seed
    )

    model_dif.fit(X_train_norm)

    scores_dif = model_dif.decision_function(
        X_test_norm
    )

    predictions_dif = model_dif.predict(
        X_test_norm
    )

    ba_dif = balanced_accuracy_score(
        y_test,
        predictions_dif
    )

    auc_dif = roc_auc_score(
        y_test,
        scores_dif
    )

    results["DIF"]["BA"].append(ba_dif)
    results["DIF"]["ROC_AUC"].append(auc_dif)

    # 8. Print current split results

    print("\nResults:")

    print(
        f"IForest: BA={ba_iforest:.4f}, "
        f"ROC AUC={auc_iforest:.4f}"
    )

    print(
        f"LODA: BA={ba_loda:.4f}, "
        f"ROC AUC={auc_loda:.4f}"
    )

    print(
        f"DIF: BA={ba_dif:.4f}, "
        f"ROC AUC={auc_dif:.4f}"
    )


# 9. Calculate mean and standard deviation

summary = []

for model_name, metrics in results.items():

    mean_ba = np.mean(metrics["BA"])
    std_ba = np.std(metrics["BA"])

    mean_auc = np.mean(metrics["ROC_AUC"])
    std_auc = np.std(metrics["ROC_AUC"])

    summary.append({
        "Model": model_name,
        "Mean BA": mean_ba,
        "Std BA": std_ba,
        "Mean ROC AUC": mean_auc,
        "Std ROC AUC": std_auc
    })


df_results = pd.DataFrame(summary)

print("\n================================")
print("FINAL RESULTS")
print("================================")

print(df_results.to_string(index=False))


# 10. Save results to CSV

df_results.to_csv(
    f"{OUTPUT_DIR}/results.csv",
    index=False
)

print("\nResults saved to results.csv")


# 11. Plot mean Balanced Accuracy

models = list(results.keys())

mean_ba = [
    np.mean(results[m]["BA"])
    for m in models
]

std_ba = [
    np.std(results[m]["BA"])
    for m in models
]

fig, ax = plt.subplots(figsize=(8, 5))

ax.bar(
    models,
    mean_ba,
    yerr=std_ba,
    capsize=5
)

ax.set_title("Mean Balanced Accuracy")
ax.set_ylabel("Balanced Accuracy")
ax.set_ylim(0, 1)
ax.grid(axis="y")

save_plot(
    fig,
    f"{OUTPUT_DIR}/balanced_accuracy.png"
)


# 12. Plot mean ROC AUC

mean_auc = [
    np.mean(results[m]["ROC_AUC"])
    for m in models
]

std_auc = [
    np.std(results[m]["ROC_AUC"])
    for m in models
]

fig, ax = plt.subplots(figsize=(8, 5))

ax.bar(
    models,
    mean_auc,
    yerr=std_auc,
    capsize=5
)

ax.set_title("Mean ROC AUC")
ax.set_ylabel("ROC AUC")
ax.set_ylim(0, 1)
ax.grid(axis="y")

save_plot(
    fig,
    f"{OUTPUT_DIR}/roc_auc.png"
)


# 13. Plot performance across 10 splits

fig, axes = plt.subplots(
    1,
    2,
    figsize=(14, 5)
)

for model_name in results:

    axes[0].plot(
        range(1, N_SPLITS + 1),
        results[model_name]["BA"],
        marker="o",
        label=model_name
    )

    axes[1].plot(
        range(1, N_SPLITS + 1),
        results[model_name]["ROC_AUC"],
        marker="o",
        label=model_name
    )


axes[0].set_title("Balanced Accuracy Across Splits")
axes[0].set_xlabel("Split")
axes[0].set_ylabel("Balanced Accuracy")
axes[0].set_ylim(0, 1)
axes[0].legend()
axes[0].grid()

axes[1].set_title("ROC AUC Across Splits")
axes[1].set_xlabel("Split")
axes[1].set_ylabel("ROC AUC")
axes[1].set_ylim(0, 1)
axes[1].legend()
axes[1].grid()

plt.tight_layout()

save_plot(
    fig,
    f"{OUTPUT_DIR}/split_comparison.png"
)

print(f"All results saved in {OUTPUT_DIR}/")
