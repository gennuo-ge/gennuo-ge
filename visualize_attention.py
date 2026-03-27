"""
visualize_attention.py
======================
Visualize Transformer attention patterns from pre-computed CSV data files.

Generates three output images in the output/ directory:
  1. attention_1d_comparison.png  - 1D attention curves (all-layer mean vs last layer)
  2. attention_2d_heatmap.png     - 2D attention heatmap (101x101 matrix)
  3. attention_query_profiles.png - Attention profiles for selected query positions

Usage:
    python visualize_attention.py

Data files expected in data/:
    test_all_layers_mean_1d.csv   - All-layer mean 1D attention (required)
    test_last_layer_1d.csv        - Last layer 1D attention (required)
    test_all_layers_mean_matrix.csv - 101x101 attention matrix (optional;
                                       random demo data used if missing)
"""

import os
import numpy as np
import pandas as pd
import matplotlib
import matplotlib.pyplot as plt

matplotlib.use("Agg")  # non-interactive backend for saving files

# ---------------------------------------------------------------------------
# Paths
# ---------------------------------------------------------------------------
DATA_DIR = os.path.join(os.path.dirname(__file__), "data")
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "output")
os.makedirs(OUTPUT_DIR, exist_ok=True)

ALL_LAYERS_1D_CSV = os.path.join(DATA_DIR, "test_all_layers_mean_1d.csv")
LAST_LAYER_1D_CSV = os.path.join(DATA_DIR, "test_last_layer_1d.csv")
MATRIX_CSV = os.path.join(DATA_DIR, "test_all_layers_mean_matrix.csv")

DPI = 150
SEQ_LEN = 101


# ---------------------------------------------------------------------------
# Figure 1: 1D attention comparison (all-layer mean vs last layer)
# ---------------------------------------------------------------------------
def plot_1d_comparison(all_layers_df: pd.DataFrame, last_layer_df: pd.DataFrame) -> None:
    """Plot and save the 1D attention comparison figure."""
    positions_all = all_layers_df["position"].values
    attn_all = all_layers_df["attention"].values

    positions_last = last_layer_df["position"].values
    attn_last = last_layer_df["attention"].values

    fig, ax = plt.subplots(figsize=(12, 5))

    ax.plot(positions_all, attn_all, color="steelblue", linewidth=1.5,
            label="All-layer mean")
    ax.plot(positions_last, attn_last, color="darkorange", linewidth=1.5,
            label="Last layer")

    # Annotate the position with the strongest (most negative) attention for each curve
    for attn, positions, color in [
        (attn_all, positions_all, "steelblue"),
        (attn_last, positions_last, "darkorange"),
    ]:
        min_idx = int(np.argmin(attn))
        ax.annotate(
            f"pos {positions[min_idx]}\n({attn[min_idx]:.3f})",
            xy=(positions[min_idx], attn[min_idx]),
            xytext=(positions[min_idx] + 3, attn[min_idx] + 0.05),
            arrowprops=dict(arrowstyle="->", color=color, lw=1.2),
            fontsize=8,
            color=color,
        )

    ax.set_xlabel("Sequence Position", fontsize=11)
    ax.set_ylabel("Attention Value", fontsize=11)
    ax.set_title("1D Attention Comparison: All-layer Mean vs Last Layer", fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(1, SEQ_LEN)

    out_path = os.path.join(OUTPUT_DIR, "attention_1d_comparison.png")
    fig.tight_layout()
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)
    print(f"Saved: {out_path}")


# ---------------------------------------------------------------------------
# Figure 2: 2D attention heatmap
# ---------------------------------------------------------------------------
def plot_2d_heatmap(matrix: np.ndarray) -> None:
    """Plot and save the 2D attention heatmap."""
    fig, ax = plt.subplots(figsize=(8, 7))

    im = ax.imshow(
        matrix,
        aspect="auto",
        origin="upper",
        cmap="viridis",
        extent=[1, SEQ_LEN, SEQ_LEN, 1],
    )
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Attention value")

    ax.set_xlabel("Key Position", fontsize=11)
    ax.set_ylabel("Query Position", fontsize=11)
    ax.set_title("2D Attention Heatmap (All-layer Mean)", fontsize=13)

    out_path = os.path.join(OUTPUT_DIR, "attention_2d_heatmap.png")
    fig.tight_layout()
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)
    print(f"Saved: {out_path}")


# ---------------------------------------------------------------------------
# Figure 3: Query position profiles
# ---------------------------------------------------------------------------
def plot_query_profiles(matrix: np.ndarray) -> None:
    """Plot and save attention profiles for selected query positions."""
    # Query positions (1-indexed) and their 0-indexed row numbers
    query_positions = [1, 25, 50, 75, 101]
    row_indices = [p - 1 for p in query_positions]

    key_positions = np.arange(1, SEQ_LEN + 1)
    colors = plt.cm.tab10(np.linspace(0, 0.5, len(query_positions)))

    fig, ax = plt.subplots(figsize=(12, 5))

    for row_idx, q_pos, color in zip(row_indices, query_positions, colors):
        ax.plot(key_positions, matrix[row_idx, :], linewidth=1.5,
                color=color, label=f"Query pos {q_pos}")

    ax.set_xlabel("Key Position", fontsize=11)
    ax.set_ylabel("Attention Value", fontsize=11)
    ax.set_title("Attention Profiles for Selected Query Positions", fontsize=13)
    ax.legend(fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.set_xlim(1, SEQ_LEN)

    out_path = os.path.join(OUTPUT_DIR, "attention_query_profiles.png")
    fig.tight_layout()
    fig.savefig(out_path, dpi=DPI)
    plt.close(fig)
    print(f"Saved: {out_path}")


# ---------------------------------------------------------------------------
# Load matrix (real data or demo)
# ---------------------------------------------------------------------------
def load_matrix() -> np.ndarray:
    """
    Load the 101x101 attention matrix from CSV if it exists.
    Falls back to a random demo matrix when the file is missing.
    """
    if os.path.exists(MATRIX_CSV):
        print(f"Loading matrix from {MATRIX_CSV} ...")
        matrix = np.loadtxt(MATRIX_CSV, delimiter=",")
        if matrix.shape != (SEQ_LEN, SEQ_LEN):
            raise ValueError(
                f"Expected matrix shape ({SEQ_LEN}, {SEQ_LEN}), "
                f"got {matrix.shape}. Check {MATRIX_CSV}."
            )
        return matrix
    else:
        print(
            f"[INFO] {MATRIX_CSV} not found. "
            "Using random demo data for Figure 2 and Figure 3.\n"
            "       Place the real matrix CSV at the path above to use actual data."
        )
        rng = np.random.default_rng(42)
        # Simulate a plausible attention pattern: diagonal + noise
        base = np.zeros((SEQ_LEN, SEQ_LEN))
        for i in range(SEQ_LEN):
            base[i, max(0, i - 5): i + 1] = 1.0  # left-context bias
        base += rng.normal(0, 0.1, base.shape)
        return base


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main() -> None:
    # Load 1D data
    print(f"Loading 1D data from {ALL_LAYERS_1D_CSV} ...")
    all_layers_df = pd.read_csv(ALL_LAYERS_1D_CSV)

    print(f"Loading 1D data from {LAST_LAYER_1D_CSV} ...")
    last_layer_df = pd.read_csv(LAST_LAYER_1D_CSV)

    # Load matrix data
    matrix = load_matrix()

    # Generate figures
    print("\nGenerating figures ...")
    plot_1d_comparison(all_layers_df, last_layer_df)
    plot_2d_heatmap(matrix)
    plot_query_profiles(matrix)

    print("\nDone. All output images saved to:", OUTPUT_DIR)


if __name__ == "__main__":
    main()
