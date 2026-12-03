import argparse
import csv
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import balanced_accuracy_score, roc_auc_score
from pyod.models.ocsvm import OCSVM
from pyod.models.deep_svdd import DeepSVDD
from pyod.utils.utility import standardizer

from utils import DATA_DIR, RESULTS_DIR, ensure_dir, load_odds_mat

RANDOM_STATE = 42
CONTAMINATION_FALLBACK = 0.10

def fit_and_evaluate(model, X_train, X_test, y_test, name):
    model.fit(X_train)
    pred = model.predict(X_test)
    scores = model.decision_function(X_test)
    ba = balanced_accuracy_score(y_test, pred)
    auc = roc_auc_score(y_test, scores)
    print(f"{name:<28} BA={ba:.4f}  ROC AUC={auc:.4f}")
    return {"model": name, "balanced_accuracy": ba, "roc_auc": auc}

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(DATA_DIR / "shuttle.mat"))
    parser.add_argument("--epochs", type=int, default=30)
    args = parser.parse_args()

    X, y = load_odds_mat(args.data)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.50, random_state=RANDOM_STATE, stratify=y
    )
    # Fit scaling on train only, then apply the same transformation to test.
    X_train, X_test = standardizer(X_train, X_test)
    contamination = float(np.mean(y_train))
    if not 0 < contamination < 0.5:
        contamination = CONTAMINATION_FALLBACK

    print(f"Shuttle shape: {X.shape}; train/test: {X_train.shape}/{X_test.shape}")
    print(f"Training contamination used for thresholds: {contamination:.4f}")

    output_dir = ensure_dir(RESULTS_DIR / "ex3")
    results = []

    ocsvm = OCSVM(kernel="rbf", contamination=contamination, verbose=0)
    results.append(fit_and_evaluate(ocsvm, X_train, X_test, y_test, "OCSVM (RBF)"))

    # Disable DeepSVDD's own preprocessing because we need to
    # normalize X_train/X_test using train-set statistics.
    deep = DeepSVDD(
        n_features=X_train.shape[1], hidden_neurons=[32, 16],
        epochs=args.epochs, batch_size=256, contamination=contamination,
        preprocessing=False, verbose=0, random_state=RANDOM_STATE
    )
    results.append(fit_and_evaluate(deep, X_train, X_test, y_test,
                                    "DeepSVDD [32, 16]"))

    # Compare multiple network architectures
    architectures = [[64, 32], [32, 16, 8], [16, 8]]
    for architecture in architectures:
        print(f"\nTraining DeepSVDD architecture {architecture}...")
        model = DeepSVDD(
            n_features=X_train.shape[1], hidden_neurons=architecture,
            epochs=args.epochs, batch_size=256, contamination=contamination,
            preprocessing=False, verbose=0, random_state=RANDOM_STATE
        )
        results.append(fit_and_evaluate(
            model, X_train, X_test, y_test,
            f"DeepSVDD {architecture}"
        ))

    with open(output_dir / "metrics.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=results[0].keys())
        writer.writeheader()
        writer.writerows(results)

    print(f"\nMetrics saved in: {output_dir / 'metrics.csv'}")

if __name__ == "__main__":
    main()
