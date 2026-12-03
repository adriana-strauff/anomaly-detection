from pathlib import Path
import numpy as np
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
RESULTS_DIR = ROOT / "results"

def ensure_dir(path):
    Path(path).mkdir(parents=True, exist_ok=True)
    return Path(path)

def load_odds_mat(path):
    mat = loadmat(path)
    if "X" not in mat or "y" not in mat:
        raise KeyError(f"{path} must contain variables 'X' and 'y'. Found: {list(mat)}")
    X = np.asarray(mat["X"], dtype=float)
    y = np.asarray(mat["y"]).ravel().astype(int)
    # Ensure a binary vector and the expected ODDS label convention.
    values = set(np.unique(y).tolist())
    if not values.issubset({0, 1}):
        raise ValueError(f"Expected ODDS labels 0/1, found {sorted(values)}")
    return X, y

def pyod_labels_to_sklearn(y):
    y = np.asarray(y).ravel().astype(int)
    return np.where(y == 1, -1, 1)

def sklearn_labels_to_pyod(y):
    y = np.asarray(y).ravel()
    return (1 - y) // 2

def evaluate_binary(y_true, y_pred, scores):
    from sklearn.metrics import balanced_accuracy_score, roc_auc_score
    return {
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "roc_auc": float(roc_auc_score(y_true, scores)),
    }
