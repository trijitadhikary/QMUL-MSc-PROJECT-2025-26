# Project Architecture

## 1. Project Structure

```mermaid
graph TB
    subgraph Sweep_Scripts["Sweep Scripts (root/)"]
        run_two_stage_hybrid_sweep.py
        run_prior_search_order_sweep.py
        run_directional_prior_sweep.py
        run_degree_sweep.py
        run_density_sweep.py
        run_noise_impact_sweep.py
        run_multiplicative_sweep.py
        run_sachs_sweep.py
    end

    subgraph src["src/"]
        subgraph generators["generators/"]
            linear_gaussian.py
            nonlinear_gaussian.py
            prior_knowledge.py
            real_data.py
        end

        subgraph models["models/"]
            pc.py
            ges.py
            notears.py
            soft_prior_ges.py
            soft_prior_notears.py
            two_stage_hybrid.py
            result.py
        end

        subgraph experiments["experiments/"]
            runner.py
        end

        subgraph utils["utils/"]
            metrics.py
            ensemble.py
        end

        main.py
    end

    subgraph tests["tests/"]
        test_prior_knowledge.py
        test_soft_prior_methods.py
        test_linear_gaussian.py
    end

    Sweep_Scripts --> runner.py
    runner.py --> generators
    runner.py --> models
    runner.py --> utils
    models --> result.py
```

---

## 2. End-to-End Pipeline Flow

```mermaid
flowchart LR
    subgraph Data["Data Generation"]
        A[Ground Truth DAG] --> B[Synthetic Data<br/>linear / nonlinear]
        A --> C[Prior Knowledge<br/>adjacency / orientation mode]
    end

    subgraph Dispatch["Experiment Runner"]
        D[ExperimentConfig] --> E{Algorithm?}
    end

    subgraph Algorithms["Algorithms"]
        F[PC] --- Fx("no prior support")
        G[GES] --- Gx("no prior support")
        H[NOTEARS] --- Hx("no prior support")
        I[SoftPriorGES] --- Ix["prior as discrete penalty<br/>+ search ordering"]
        J[SoftPriorNOTEARS] --- Jx["prior as differentiable penalty<br/>additive / multiplicative"]
        K[TwoStageHybrid] --- Kx["Stage 1: GES + prior as constraint<br/>Stage 2: NOTEARS + prior as preference"]
    end

    subgraph Eval["Evaluation"]
        L[Compute Metrics] --> M[SHD, Adj F1, Orient F1]
    end

    A --> B
    B --> E
    C --> E
    E --> Algorithms
    Algorithms --> L
```

---

## 3. Two-Stage Hybrid — Detailed Flow

```mermaid
flowchart TB
    subgraph Input["Input"]
        P[PriorKnowledgeSet]:::prior
        D[Dataset X]:::data
    end

    subgraph Stage1["Stage 1 — Structural Constraint"]
        direction TB
        GES[SoftPriorGES._greedy_dag_search] --> ORD[prior_search_order=True]
        ORD --> ORDERING["ADD phase ordering:<br/>① present-prior edges first<br/>② no-prior edges next<br/>③ absent-prior edges last"]
        ORDERING --> PEN1["+ prior_scale × λ × I[violated]<br/>subtracted from BIC score"]
        PEN1 --> DAG1[Estimated DAG]
        DAG1 --> SKEL["symmetrize: (dag + dag.T) > 0"]
        SKEL --> S[Binary Skeleton Mask]
    end

    subgraph Stage2["Stage 2 — Soft Preference"]
        direction TB
        NOT[SoftPriorNOTEARS] --> MASK["skeleton_mask = Stage 1 skeleton<br/>hard zeros outside skeleton"]
        MASK --> PEN2["smooth prior penalty<br/>exp / 1−exp / log1p / l1 shapes<br/>biases direction"]
        PEN2 --> ORIENT[Oriented DAG]
    end

    P --> GES
    D --> GES
    P --> NOT
    S --> MASK
    D --> NOT

    classDef prior fill:#e1f5fe,stroke:#01579b
    classDef data fill:#f3e5f5,stroke:#4a148c
```

---

## 4. Prior Knowledge Generation

```mermaid
flowchart LR
    subgraph Modes["Generation Modes"]
        ADJ[adjacency mode] --> PAIRS["sample n×(n−1) directed pairs<br/>with coverage fraction"]
        ADJ --> ABSENT["include_absent_edges flag"]
        ORIEN[orientation mode] --> EDGEPAIR["for each true edge i→j:<br/>  (i,j) present=True<br/>  (j,i) present=False"]
    end

    subgraph Params["Common Parameters"]
        COV[coverage]
        ERR[error_rate]
        CONF[confidence_scheme: fixed / uniform_random / tiered]
    end

    subgraph Output["PriorKnowledgeSet"]
        MAT[as_confidence_matrix: n×n<br/>+λ = present claim<br/>−λ = absent claim<br/>0 = no prior]
        PRES[present_statements]
        ABS[absent_statements]
    end

    Modes --> Output
    Params --> Output
```

---

## 5. Algorithm Comparison — Prior Integration

| Algorithm | Prior Mechanism | Constraint Type | Stage |
|-----------|---------------|-----------------|-------|
| **PC** | None | — | Skeleton + orientation |
| **GES** | None | — | Full DAG |
| **NOTEARS** | None | — | Full DAG |
| **SoftPriorGES** | Discrete penalty `λ·I[violated]` on BIC + ADd phase reordering | Soft (score) + hard (skip) | Full DAG |
| **SoftPriorNOTEARS** | Differentiable smooth penalty (4 shapes) × additive/multiplicative | Soft (regularization) | Full DAG |
| **TwoStageHybrid** | Stage 1: prior search order + BIC penalty → skeleton. Stage 2: skeleton mask + soft NOTEARS penalty → orientation | **Structural (Stage 1) + Soft (Stage 2)** | Two-stage |

---

## 6. Metrics Evaluation

```mermaid
flowchart LR
    T[True Adjacency] --> SHD[SHD: count of edge<br/>differences]
    E[Estimated Adjacency] --> SHD
    T --> AF1["Adjacency F1:<br/>edge existence only"]
    E --> AF1
    T --> OF1["Orientation F1:<br/>direction correctness<br/>among found edges"]
    E --> OF1
```

---

## 7. Experiment Runner — Config Fields

```mermaid
mindmap
  ExperimentConfig
    Data
      n_nodes
      n_samples
      edge_prob
      graph_type
      mechanism
      noise_type
      snr
    Prior
      prior_mode
      prior_coverage
      prior_error_rate
      prior_confidence_scheme
      prior_scale
      present/absent_penalty_scale
    Algorithm
      algorithm
      lambda1
      w_threshold
      prior_search_order
    NOTEARS-specific
      present_sharpness
      present_penalty_shape
      prior_penalty_mode
```
