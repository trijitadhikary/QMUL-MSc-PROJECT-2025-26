"""Real-world dataset loaders for causal discovery evaluation.

Currently supports the Sachs protein-signaling network (Sachs et al.,
Science 2005), the de facto standard benchmark for causal discovery in
systems biology.
"""

from __future__ import annotations

from pathlib import Path
from urllib.request import urlretrieve

import numpy as np
import pandas as pd

from src.generators.linear_gaussian import SyntheticDataset

# ---------------------------------------------------------------------------
# Sachs (protein signalling, 11 nodes, 853 observational samples)
# ---------------------------------------------------------------------------

SACHS_URL = "https://www.bnlearn.com/research/sachs05/sachs.data.txt"

# Canonical 11 protein names in the order they appear in the bnlearn CSV.
SACHS_NODE_NAMES = [
    "Raf",
    "Mek",
    "Plcg",
    "PIP2",
    "PIP3",
    "Erk",
    "Akt",
    "PKA",
    "PKC",
    "P38",
    "Jnk",
]

# Consensus directed edges (17 edges, DAG).  Each entry is (from, to) using
# 0-based indices into SACHS_NODE_NAMES.
_SACHS_CONSENSUS_EDGES = [
    (8, 0),   # PKC -> Raf
    (8, 1),   # PKC -> Mek
    (8, 5),   # PKC -> Erk
    (8, 9),   # PKC -> P38
    (8, 10),  # PKC -> Jnk
    (7, 0),   # PKA -> Raf
    (7, 1),   # PKA -> Mek
    (7, 5),   # PKA -> Erk
    (7, 6),   # PKA -> Akt
    (7, 9),   # PKA -> P38
    (7, 10),  # PKA -> Jnk
    (0, 1),   # Raf -> Mek
    (1, 5),   # Mek -> Erk
    (1, 6),   # Mek -> Akt
    (2, 3),   # Plcg -> PIP2
    (3, 4),   # PIP2 -> PIP3
    (4, 6),   # PIP3 -> Akt
]


def _build_sachs_adjacency() -> np.ndarray:
    """Build the 11×11 consensus adjacency matrix for the Sachs network."""
    adj = np.zeros((11, 11), dtype=int)
    for i, j in _SACHS_CONSENSUS_EDGES:
        adj[i, j] = 1
    return adj


def _download_sachs_data(cache_dir: str | Path | None = None) -> pd.DataFrame:
    """Download (or load cached) Sachs protein-signalling data.

    Parameters
    ----------
    cache_dir:
        Directory to cache the downloaded CSV.  Defaults to
        ``data/real_datasets`` under the project root.

    Returns
    -------
    pd.DataFrame
        853 rows × 11 columns of continuous protein measurements.
    """
    if cache_dir is None:
        cache_dir = Path(__file__).resolve().parents[2] / "data" / "real_datasets"
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_path = cache_dir / "sachs.csv"

    if not cache_path.exists():
        urlretrieve(SACHS_URL, cache_path)

    return pd.read_csv(cache_path, sep="\t")


SACHS_ADJACENCY = _build_sachs_adjacency()


def load_sachs_dataset(
    n_samples: int | None = None,
    cache_dir: str | Path | None = None,
) -> SyntheticDataset:
    """Load the Sachs protein-signalling dataset with consensus ground truth.

    Parameters
    ----------
    n_samples:
        Number of rows to subsample (default ``None`` = all 853).
    cache_dir:
        Directory to cache the downloaded CSV (default:
        ``data/real_datasets`` under the project root).

    Returns
    -------
    SyntheticDataset
        A frozen dataset with fields ``data`` (pd.DataFrame),
        ``adjacency`` (11×11 consensus DAG), and ``node_names``.
    """
    df = _download_sachs_data(cache_dir=cache_dir)
    if n_samples is not None:
        df = df.iloc[:n_samples].reset_index(drop=True)

    return SyntheticDataset(
        data=df,
        adjacency=SACHS_ADJACENCY.copy(),
        node_names=SACHS_NODE_NAMES[:],
    )
