import argparse
import csv
import numpy as np
from scipy.stats import mode
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import OneClassSVM
from sklearn.metrics import balanced_accuracy_score, make_scorer

from utils import DATA_DIR, RESULTS_DIR, ensure_dir, load_odds_mat, pyod_labels_to_sklearn

RANDOM_STATE = 42

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", default=str(DATA_DIR / "cardio.mat"))
    parser.add_argument("--cv", type=int, default=5)
    args = parser.parse_args()

    X, y_pyod = load_odds_mat(args.data)
    X_train, X_test, y_train_pyod, y_test_pyod = train_test_split(
        X, y_pyod, train_size=0.40, random_state=RANDOM_STATE, stratify=y_pyod
    )
    y_train = pyod_labels_to_sklearn(y_train_pyod)
    y_test = pyod_labels_to_sklearn(y_test_pyod)
    contamination = float(np.mean(y_train_pyod))

    print(f"Cardio shape: {X.shape}; features: {X.shape[1]}")
    print(f"Train/test sizes: {len(X_train)}/{len(X_test)}")
    print(f"Training contamination: {contamination:.4f}")

    pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("ocsvm", OneClassSVM()),
    ])
    nu_values = sorted(set([0.03, 0.05, contamination, 0.12, 0.20, 0.30]))
    param_grid = {
        "ocsvm__kernel": ["linear", "rbf", "poly", "sigmoid"],
        "ocsvm__nu": nu_values,
        "ocsvm__gamma": ["scale", "auto", 0.01, 0.1, 1.0],
    }
    cv = StratifiedKFold(n_splits=args.cv, shuffle=True, random_state=RANDOM_STATE)
    scorer = make_scorer(balanced_accuracy_score)
    search = GridSearchCV(
        estimator=pipe, param_grid=param_grid, scoring=scorer,
        cv=cv, n_jobs=-1, refit=True, verbose=1
    )
    search.fit(X_train, y_train)

    best_model = search.best_estimator_
    y_test_pred = best_model.predict(X_test)
    test_ba = balanced_accuracy_score(y_test, y_test_pred)

    print("\nBest parameters:")
    print(search.best_params_)
    print(f"Best mean CV balanced accuracy: {search.best_score_:.4f}")
    print(f"Test balanced accuracy:        {test_ba:.4f}")

    output_dir = ensure_dir(RESULTS_DIR / "ex2")
    with open(output_dir / "grid_search_results.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["rank", "mean_cv_balanced_accuracy", "std_cv_balanced_accuracy",
                         "params"])
        for rank, mean_score, std_score, params in zip(
            search.cv_results_["rank_test_score"],
            search.cv_results_["mean_test_score"],
            search.cv_results_["std_test_score"],
            search.cv_results_["params"]
        ):
            writer.writerow([rank, mean_score, std_score, params])

    with open(output_dir / "best_result.txt", "w") as f:
        f.write(f"Best parameters: {search.best_params_}\n")
        f.write(f"Best mean CV balanced accuracy: {search.best_score_:.6f}\n")
        f.write(f"Test balanced accuracy: {test_ba:.6f}\n")
    print(f"Results saved in: {output_dir}")

if __name__ == "__main__":
    main()
