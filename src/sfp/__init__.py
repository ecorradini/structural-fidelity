"""sfp: Structural-Fidelity Profile experiment library (Paper A).

A null-calibrated, multiplex-aware diagnostic suite for LLM-agent network
simulations. See LIB_NOTES.md for the documented public API.

Modules
-------
metrics    : the five SFP components (single-layer + multiplex + community),
             standardized divergence D_phi, and per-component 95th-pct FAIL thresholds.
nulls      : configuration-model null, dk-2.1 double-edge-swap null,
             multiplex layer-shuffle null, and an ensemble sampler.
baselines  : IDGG-style fidelity score, degree-distribution MMD, control MMD.
classical  : (degree-corrected) SBM / correlated-multiplex blockmodel fit+sample.
cmsbm      : CMSBM(n,B,tau) generator, tau estimator, constant-degree (tau_lo,tau_hi).
rewire     : Xulvi-Brunet-Sokolov degree-preserving assortativity rewiring.
gabm       : LLM GABM runner (knobs: persona_richness, recommender, model, n, rounds, seed).
floor      : real-vs-real SFP via temporal / random-subsample split halves.
data       : loaders for CS-Aarhus + downloaders for >=2 more public multiplex datasets.

Fixed random seed convention: 42.
"""

SEED = 42

__all__ = [
    "metrics", "nulls", "baselines", "classical", "cmsbm",
    "rewire", "gabm", "floor", "data", "SEED",
]
