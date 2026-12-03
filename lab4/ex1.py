import argparse
import numpy as np
import matplotlib.pyplot as plt
from pyod.utils.data import generate_data
from pyod.models.ocsvm import OCSVM
from pyod.models.deep_svdd import DeepSVDD
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

from utils import RESULTS_DIR, ensure_dir

CONTAMINATION = 0.15
RANDOM_STATE = 42

def plot_four_panels(X_train, X_test, y_train_true, y_test_true,
                     y_train_pred, y_test_pred, title, output_path):
    """Four 3D panels: train/test ground truth and train/test predictions."""
    fig = plt.figure(figsize=(14, 11))
    panels = [
        (X_train, y_train_true, "Training — ground truth"),
        (X_test, y_test_true, "Testing — ground truth"),
        (X_train, y_train_pred, "Training — predicted"),
        (X_test, y_test_pred, "Testing — predicted"),
    ]
    for i, (X, labels, subtitle) in enumerate(panels, 1):
        ax = fig.add_subplot(2, 2, i, projection="3d")
        labels = np.asarray(labels).astype(int)
        normal = labels == 0
        anomaly = labels == 1
        ax.scatter(X[normal, 0], X[normal, 1], X[normal, 2],
                   s=14, alpha=0.65, label="Inliers (0)")
        ax.scatter(X[anomaly, 0], X[anomaly, 1], X[anomaly, 2],
                   s=22, alpha=0.8, marker="x", label="Outliers (1)")
        ax.set_title(subtitle)
        ax.set_xlabel("Feature 1")
        ax.set_ylabel("Feature 2")
        ax.set_zlabel("Feature 3")
        ax.legend(loc="best")
    fig.suptitle(title, fontsize=15)
    fig.tight_layout()
    fig.savefig(output_path, dpi=160, bbox_inches="tight")
    plt.close(fig)

def evaluate_model(name, model, X_train, X_test, y_train, y_test, output_dir):
    model.fit(X_train)
    y_train_pred = model.labels_
    y_test_pred = model.predict(X_test)
    train_scores = model.decision_scores_
    test_scores = model.decision_function(X_test)

    print(f"\n{name}")
    print(f"  Test balanced accuracy: {balanced_accuracy_score(y_test, y_test_pred):.4f}")
    print(f"  Test ROC AUC:           {roc_auc_score(y_test, test_scores):.4f}")
    print(f"  Train balanced accuracy:{balanced_accuracy_score(y_train, y_train_pred):.4f}")

    plot_four_panels(
        X_train, X_test, y_train, y_test, y_train_pred, y_test_pred,
        f"{name}: ground truth vs predictions",
        output_dir / f"{name.lower().replace(' ', '_')}_four_panels.png"
    )
    return {
        "model": name,
        "test_balanced_accuracy": balanced_accuracy_score(y_test, y_test_pred),
        "test_roc_auc": roc_auc_score(y_test, test_scores),
    }

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=30,
                        help="DeepSVDD epochs (increase for final runs if desired)")
    args = parser.parse_args()

    output_dir = ensure_dir(RESULTS_DIR / "ex1")
    X_train, X_test, y_train, y_test = generate_data(
        n_train=300, n_test=200, n_features=3,
        contamination=CONTAMINATION, random_state=RANDOM_STATE
    )
    print("Data shapes:", X_train.shape, X_test.shape)
    print("Train contamination:", float(np.mean(y_train)))
    print("Test contamination:", float(np.mean(y_test)))

    results = []
    # PyOD OCSVM: requested linear kernel.
    linear = OCSVM(kernel="linear", contamination=CONTAMINATION, verbose=0)
    results.append(evaluate_model("OCSVM linear", linear, X_train, X_test,
                                  y_train, y_test, output_dir))

    # Repeat with RBF kernel to observe how the boundary changes.
    rbf = OCSVM(kernel="rbf", contamination=CONTAMINATION, verbose=0)
    results.append(evaluate_model("OCSVM RBF", rbf, X_train, X_test,
                                  y_train, y_test, output_dir))

    deep = DeepSVDD(
        n_features=X_train.shape[1], hidden_neurons=[16, 8],
        epochs=args.epochs, batch_size=32, contamination=CONTAMINATION,
        preprocessing=True, verbose=0, random_state=RANDOM_STATE
    )
    results.append(evaluate_model("DeepSVDD", deep, X_train, X_test,
                                  y_train, y_test, output_dir))

    import csv
    with open(output_dir / "metrics.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)
    print(f"\nPlots and metrics saved in: {output_dir}")

if __name__ == "__main__":
    main()
