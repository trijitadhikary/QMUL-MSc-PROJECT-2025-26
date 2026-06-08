"""Tests for degree/density settings in graph generation and experiment runs.

Covers:
  - edge_prob controls graph density across all graph types
  - max_in_degree / max_out_degree caps are respected
  - degree caps only apply when graph_type='degree_bounded'
  - Asymmetric degree caps work correctly
  - Degree-bounded graphs produce bounded degree distributions
  - Different graph types produce different degree distributions
  - Experiment config serialises degree parameters correctly
  - run_single succeeds with degree_bounded graphs
"""

import networkx as nx
import numpy as np
import pytest

from src.experiments.runner import (
    ExperimentConfig,
    build_density_sweep,
    build_noise_sweep,
    run_single,
)
from src.generators.linear_gaussian import (
    _degree_bounded_adjacency,
    _erdos_renyi_adjacency,
    _scale_free_adjacency,
    generate_linear_gaussian_dag_data,
)

# ---------------------------------------------------------------------------
# Generator-level tests
# ---------------------------------------------------------------------------

class TestEdgeProbControlsDensity:
    """edge_prob should produce roughly the expected edge counts."""

    @pytest.mark.parametrize("graph_type", ["erdos_renyi", "scale_free", "degree_bounded"])
    def test_higher_edge_prob_gives_more_edges(self, graph_type: str) -> None:
        n_nodes = 20
        rng_lo = np.random.default_rng(0)
        rng_hi = np.random.default_rng(0)

        adj_lo = generate_linear_gaussian_dag_data(
            n_samples=10, n_nodes=n_nodes, edge_prob=0.1, seed=0,
            graph_type=graph_type, max_in_degree=n_nodes, max_out_degree=n_nodes,
        ).adjacency
        adj_hi = generate_linear_gaussian_dag_data(
            n_samples=10, n_nodes=n_nodes, edge_prob=0.6, seed=0,
            graph_type=graph_type, max_in_degree=n_nodes, max_out_degree=n_nodes,
        ).adjacency

        assert adj_lo.sum() < adj_hi.sum(), (
            f"{graph_type}: edge_prob=0.1 gave {adj_lo.sum()} edges, "
            f"edge_prob=0.6 gave {adj_hi.sum()} edges"
        )

    def test_edge_prob_zero_yields_no_edges(self) -> None:
        adj = generate_linear_gaussian_dag_data(
            n_samples=10, n_nodes=10, edge_prob=0.0, seed=42,
        ).adjacency
        assert adj.sum() == 0

    def test_edge_prob_one_yields_full_dag(self) -> None:
        n_nodes = 8
        adj = generate_linear_gaussian_dag_data(
            n_samples=10, n_nodes=n_nodes, edge_prob=1.0, seed=42,
        ).adjacency
        # Full lower-triangular DAG: n*(n-1)/2 edges
        expected = n_nodes * (n_nodes - 1) // 2
        assert adj.sum() == expected


class TestDegreeBoundedCaps:
    """max_in_degree and max_out_degree are respected."""

    @pytest.mark.parametrize("max_in", [1, 2, 3])
    def test_max_in_degree_respected(self, max_in: int) -> None:
        n_nodes = 15
        rng = np.random.default_rng(42)
        adj = _degree_bounded_adjacency(
            n_nodes, edge_prob=0.5, rng=rng,
            max_in_degree=max_in, max_out_degree=None,
        )
        in_deg = adj.sum(axis=0)
        assert in_deg.max() <= max_in, (
            f"Max in-degree was {in_deg.max()}, cap is {max_in}"
        )

    @pytest.mark.parametrize("max_out", [1, 2, 3])
    def test_max_out_degree_respected(self, max_out: int) -> None:
        n_nodes = 15
        rng = np.random.default_rng(42)
        adj = _degree_bounded_adjacency(
            n_nodes, edge_prob=0.5, rng=rng,
            max_in_degree=None, max_out_degree=max_out,
        )
        out_deg = adj.sum(axis=1)
        assert out_deg.max() <= max_out, (
            f"Max out-degree was {out_deg.max()}, cap is {max_out}"
        )

    def test_asymmetric_caps_respected(self) -> None:
        """Different in-degree and out-degree caps."""
        n_nodes = 15
        rng = np.random.default_rng(42)
        adj = _degree_bounded_adjacency(
            n_nodes, edge_prob=0.5, rng=rng,
            max_in_degree=1, max_out_degree=4,
        )
        in_deg = adj.sum(axis=0)
        out_deg = adj.sum(axis=1)
        assert in_deg.max() <= 1, f"Max in-degree was {in_deg.max()}"
        assert out_deg.max() <= 4, f"Max out-degree was {out_deg.max()}"

    def test_both_caps_simultaneously(self) -> None:
        n_nodes = 12
        rng = np.random.default_rng(42)
        adj = _degree_bounded_adjacency(
            n_nodes, edge_prob=0.6, rng=rng,
            max_in_degree=2, max_out_degree=2,
        )
        in_deg = adj.sum(axis=0)
        out_deg = adj.sum(axis=1)
        assert in_deg.max() <= 2
        assert out_deg.max() <= 2
        # Total edges must be consistent with both caps
        assert adj.sum() <= n_nodes * 2

    def test_none_caps_returns_er(self) -> None:
        """When both caps are None, result should match ER at same density."""
        n_nodes = 15
        rng = np.random.default_rng(42)
        adj_bounded = _degree_bounded_adjacency(
            n_nodes, edge_prob=0.4, rng=rng,
            max_in_degree=None, max_out_degree=None,
        )
        rng = np.random.default_rng(42)
        adj_er = _erdos_renyi_adjacency(n_nodes, 0.4, rng)
        np.testing.assert_array_equal(adj_bounded, adj_er)


class TestDegreeCapsOnlyApplyToDegreeBounded:
    """Degree caps are ignored for erdos_renyi and scale_free."""

    def test_erdos_renyi_ignores_caps(self) -> None:
        n_nodes = 10
        adj = generate_linear_gaussian_dag_data(
            n_samples=10, n_nodes=n_nodes, edge_prob=0.5, seed=42,
            graph_type="erdos_renyi", max_in_degree=1, max_out_degree=1,
        ).adjacency
        in_deg = adj.sum(axis=0)
        out_deg = adj.sum(axis=1)
        # ER with p=0.5 on 10 nodes can easily exceed degree-1
        assert in_deg.max() > 1 or out_deg.max() > 1, (
            "ER graph should not respect degree caps"
        )

    def test_scale_free_ignores_caps(self) -> None:
        n_nodes = 20
        adj = generate_linear_gaussian_dag_data(
            n_samples=10, n_nodes=n_nodes, edge_prob=0.3, seed=42,
            graph_type="scale_free", max_in_degree=1, max_out_degree=1,
        ).adjacency
        in_deg = adj.sum(axis=0)
        out_deg = adj.sum(axis=1)
        assert in_deg.max() > 1 or out_deg.max() > 1, (
            "Scale-free graph should not respect degree caps"
        )


class TestGraphTypesProduceDifferentDistributions:
    """Different graph types produce measurably different degree distributions."""

    def test_degree_distribution_variance(self) -> None:
        """Scale-free should have higher degree variance than ER at matched density."""
        n_nodes = 50
        edge_prob = 0.05  # sparse enough that BA produces a skewed distribution
        seed = 42

        rng_er = np.random.default_rng(seed)
        rng_sf = np.random.default_rng(seed)
        rng_db = np.random.default_rng(seed)

        adj_er = _erdos_renyi_adjacency(n_nodes, edge_prob, rng_er)
        adj_sf = _scale_free_adjacency(n_nodes, edge_prob, rng_sf)
        adj_db = _degree_bounded_adjacency(
            n_nodes, edge_prob, rng_db,
            max_in_degree=3, max_out_degree=3,
        )

        deg_er = adj_er.sum(axis=0) + adj_er.sum(axis=1)
        deg_sf = adj_sf.sum(axis=0) + adj_sf.sum(axis=1)
        deg_db = adj_db.sum(axis=0) + adj_db.sum(axis=1)

        var_er = deg_er.var()
        var_sf = deg_sf.var()
        var_db = deg_db.var()

        # Scale-free should have higher degree variance than ER
        assert var_sf > var_er * 1.2, (
            f"Expected scale-free variance ({var_sf:.2f}) to exceed "
            f"ER variance ({var_er:.2f}) by at least 20%"
        )
        # Degree-bounded should have lower variance than ER (bounded max degree)
        assert var_db < var_er * 0.8 or adj_db.sum() < adj_er.sum(), (
            f"Expected degree-bounded variance ({var_db:.2f}) to be "
            f"lower than ER ({var_er:.2f}) or have fewer edges"
        )


class TestDegreeBoundedAcyclic:
    """Degree-bounded graphs must be DAGs."""

    @pytest.mark.parametrize("max_in, max_out", [
        (1, 5), (5, 1), (2, 3), (3, 2), (None, 3), (3, None),
    ])
    def test_degree_bounded_is_always_dag(self, max_in: int | None, max_out: int | None) -> None:
        n_nodes = 12
        rng = np.random.default_rng(42)
        adj = _degree_bounded_adjacency(
            n_nodes, edge_prob=0.5, rng=rng,
            max_in_degree=max_in, max_out_degree=max_out,
        )
        graph = nx.DiGraph(adj)
        assert nx.is_directed_acyclic_graph(graph), (
            f"Degree-bounded graph with caps ({max_in}, {max_out}) is not a DAG"
        )


# ---------------------------------------------------------------------------
# Experiment runner tests
# ---------------------------------------------------------------------------

class TestExperimentConfigDegreeFields:
    """ExperimentConfig properly serialises and passes degree parameters."""

    def test_config_stores_degree_fields(self) -> None:
        cfg = ExperimentConfig(
            max_in_degree=3, max_out_degree=5,
            graph_type="degree_bounded",
        )
        assert cfg.max_in_degree == 3
        assert cfg.max_out_degree == 5
        assert cfg.graph_type == "degree_bounded"

    def test_config_defaults_degree_fields(self) -> None:
        cfg = ExperimentConfig()
        assert cfg.max_in_degree is None
        assert cfg.max_out_degree is None
        assert cfg.graph_type == "erdos_renyi"

    def test_build_density_sweep_passes_degree_caps(self) -> None:
        configs = build_density_sweep(
            edge_prob_values=[0.2, 0.4],
            algorithms=["PC", "GES"],
            graph_type="degree_bounded",
            max_in_degree=2,
            max_out_degree=3,
            seeds=[1],
        )
        for cfg in configs:
            assert cfg.graph_type == "degree_bounded"
            assert cfg.max_in_degree == 2
            assert cfg.max_out_degree == 3

    def test_build_noise_sweep_default_graph_type(self) -> None:
        """build_noise_sweep should use erdos_renyi by default (no degree fields)."""
        configs = build_noise_sweep(snr_values=[None], algorithms=["PC"])
        for cfg in configs:
            assert cfg.graph_type == "erdos_renyi"
            assert cfg.max_in_degree is None
            assert cfg.max_out_degree is None


class TestRunSingleWithDegreeSettings:
    """run_single works correctly with degree-bounded configurations."""

    @pytest.mark.parametrize("graph_type", ["erdos_renyi", "scale_free", "degree_bounded"])
    def test_run_single_graph_types_succeed(self, graph_type: str) -> None:
        cfg = ExperimentConfig(
            n_samples=100, n_nodes=6,
            edge_prob=0.4,
            graph_type=graph_type,
            max_in_degree=2 if graph_type == "degree_bounded" else None,
            max_out_degree=2 if graph_type == "degree_bounded" else None,
            algorithm="GES",
            dag_seed=1,
        )
        result = run_single(cfg)
        assert result.success, (
            f"{graph_type} failed: {result.error_message}"
        )
        assert result.graph_type == graph_type

    def test_run_single_degree_bounded_edge_count(self) -> None:
        """Degree-bounded graphs with low caps should have few edges."""
        cfg = ExperimentConfig(
            n_samples=100, n_nodes=10,
            edge_prob=0.5,
            graph_type="degree_bounded",
            max_in_degree=1, max_out_degree=1,
            algorithm="GES",
            dag_seed=5,
        )
        result = run_single(cfg)
        assert result.success
        # With caps of 1 each, at most 10 edges (each node can have at most 1 parent and 1 child)
        assert result.n_true_edges <= 10, (
            f"Expected <=10 edges with (1,1) caps, got {result.n_true_edges}"
        )

    def test_run_single_all_algorithms_with_degree_bounded(self) -> None:
        """All 5 algorithms should work with degree-bounded graphs."""
        for alg in ["PC", "GES", "NOTEARS", "SoftPriorGES", "SoftPriorNOTEARS"]:
            cfg = ExperimentConfig(
                n_samples=100, n_nodes=6,
                edge_prob=0.4,
                graph_type="degree_bounded",
                max_in_degree=2, max_out_degree=2,
                algorithm=alg,
                dag_seed=1,
                prior_seed=1,
            )
            result = run_single(cfg)
            assert result.success, f"{alg} with degree_bounded failed: {result.error_message}"

    def test_run_single_asymmetric_caps(self) -> None:
        """Asymmetric degree caps work in a full run."""
        cfg = ExperimentConfig(
            n_samples=100, n_nodes=8,
            edge_prob=0.4,
            graph_type="degree_bounded",
            max_in_degree=1, max_out_degree=4,
            algorithm="PC",
            dag_seed=3,
        )
        result = run_single(cfg)
        assert result.success
        # In-degree capped at 1: n_true_edges <= n_nodes
        assert result.n_true_edges <= 8, (
            f"Asymmetric caps: expected <=8 edges, got {result.n_true_edges}"
        )


# ---------------------------------------------------------------------------
# degree bounded can be combined with noise / prior settings
# ---------------------------------------------------------------------------

class TestDegreeBoundedWithNoiseAndPriors:
    """Degree-bounded graphs work in combination with other features."""

    def test_degree_bounded_with_snr(self) -> None:
        cfg = ExperimentConfig(
            n_samples=100, n_nodes=6,
            edge_prob=0.4,
            graph_type="degree_bounded",
            max_in_degree=2, max_out_degree=2,
            algorithm="GES",
            snr=1.0,
            dag_seed=1,
        )
        result = run_single(cfg)
        assert result.success

    def test_degree_bounded_with_soft_prior(self) -> None:
        cfg = ExperimentConfig(
            n_samples=100, n_nodes=6,
            edge_prob=0.4,
            graph_type="degree_bounded",
            max_in_degree=2, max_out_degree=2,
            algorithm="SoftPriorGES",
            prior_coverage=0.8,
            prior_error_rate=0.1,
            dag_seed=1,
            prior_seed=1,
        )
        result = run_single(cfg)
        assert result.success
