"""Tests for the real-world dataset loader (Sachs protein-signalling)."""

import networkx as nx
import numpy as np
import pytest

from src.generators.real_data import (
    SACHS_ADJACENCY,
    SACHS_NODE_NAMES,
    _SACHS_CONSENSUS_EDGES,
    load_sachs_dataset,
)


def test_sachs_consensus_graph_is_dag() -> None:
    """The consensus network must be a DAG (no directed cycles)."""
    graph = nx.DiGraph(SACHS_ADJACENCY)
    assert nx.is_directed_acyclic_graph(graph), (
        "Sachs consensus graph contains a cycle"
    )


def test_sachs_consensus_has_expected_edges() -> None:
    """The consensus should have exactly 17 directed edges."""
    assert SACHS_ADJACENCY.sum() == 17
    assert len(_SACHS_CONSENSUS_EDGES) == 17


def test_sachs_consensus_no_self_loops() -> None:
    """No edge should connect a node to itself."""
    assert np.all(SACHS_ADJACENCY.diagonal() == 0)


N_SACHS_OBS = 853  # number of observational samples in sachs.data.txt


def test_sachs_loads_full_dataset() -> None:
    """Loading the full dataset should give 853 rows × 11 columns."""
    ds = load_sachs_dataset()
    assert ds.data.shape == (N_SACHS_OBS, 11)
    assert ds.adjacency.shape == (11, 11)
    assert len(ds.node_names) == 11
    assert ds.node_names == SACHS_NODE_NAMES


def test_sachs_loads_subsample() -> None:
    """Subsampling should return exactly n_samples rows."""
    for n in [1, 50, 100, N_SACHS_OBS]:
        ds = load_sachs_dataset(n_samples=n)
        assert ds.data.shape == (n, 11)


def test_sachs_data_is_not_constant() -> None:
    """The data should contain variation (not all zeros or constant)."""
    ds = load_sachs_dataset(n_samples=100)
    for col in ds.data.columns:
        assert ds.data[col].std() > 0, f"Column {col} is constant"


def test_sachs_adjacency_is_identical_across_calls() -> None:
    """Multiple loads should return the same adjacency matrix."""
    ds1 = load_sachs_dataset(n_samples=50)
    ds2 = load_sachs_dataset(n_samples=100)
    np.testing.assert_array_equal(ds1.adjacency, ds2.adjacency)
    np.testing.assert_array_equal(ds1.adjacency, SACHS_ADJACENCY)


def test_sachs_runner_integration() -> None:
    """Run NOTEARS on Sachs data via the experiment runner."""
    from src.experiments.runner import ExperimentConfig, _run_single_internal

    config = ExperimentConfig(
        n_samples=N_SACHS_OBS,
        n_nodes=11,
        algorithm="NOTEARS",
        mechanism="sachs",
        snr=None,
        notears_w_threshold=0.01,
    )
    result = _run_single_internal(config)
    assert result.success, f"NOTEARS on Sachs failed: {result.error_message}"
    # NOTEARS should recover a non-empty graph with relaxed threshold.
    assert result.n_estimated_edges > 0, "NOTEARS produced empty graph on Sachs"
