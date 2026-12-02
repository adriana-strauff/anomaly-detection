import os
import numpy as np
import matplotlib.pyplot as plt


def create_directory(path):
    """Create a directory if it does not exist."""
    os.makedirs(path, exist_ok=True)


def save_plot(fig, path):
    """Save and close a matplotlib figure."""
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def calculate_loda_scores(X, histograms):
    """
    Calculate simplified LODA scores.

    Each score is the mean probability of the corresponding
    histogram bins across all random projections.
    Lower scores indicate more anomalous samples.
    """
    scores = []

    for sample in X:
        probabilities = []

        for histogram in histograms:
            projection = histogram["projection"]
            bin_edges = histogram["bin_edges"]
            bin_probabilities = histogram["probabilities"]

            projected_value = sample @ projection

            bin_index = np.digitize(
                projected_value,
                bin_edges
            ) - 1

            # Values outside the histogram range have zero probability.
            if bin_index < 0 or bin_index >= len(bin_probabilities):
                probability = 0.0
            else:
                probability = bin_probabilities[bin_index]

            probabilities.append(probability)

        scores.append(np.mean(probabilities))

    return np.array(scores)


def build_histograms(X, projections, n_bins, hist_range=(-5, 5)):
    """Build normalized histograms for a collection of projections."""
    histograms = []

    for projection in projections:
        projected_data = X @ projection

        hist, bin_edges = np.histogram(
            projected_data,
            bins=n_bins,
            range=hist_range
        )

        probabilities = hist / len(X)

        histograms.append({
            "projection": projection,
            "bin_edges": bin_edges,
            "probabilities": probabilities
        })

    return histograms
