import numpy as np

from scripts.run_extended_aggregation import _make_deterministic_kernel_cache
from src.federation import NISQNoiseConfig


def test_deterministic_kernel_cache_reuses_exact_analytic_call():
    calls = []

    def compute(X1, X2=None, kernel_fn=None, n_qubits=4,
                noise_cfg=None, show_progress=True, desc="Kernel"):
        calls.append((np.asarray(X1).shape, None if X2 is None else np.asarray(X2).shape))
        return np.eye(len(X1)), 1.25

    cached, stats = _make_deterministic_kernel_cache(compute)
    X = np.arange(8, dtype=float).reshape(2, 4)
    noise = NISQNoiseConfig(p_depolarizing=0.01, seed=9)
    first, first_time = cached(X, noise_cfg=noise)
    second, second_time = cached(X.copy(), noise_cfg=noise)

    assert np.array_equal(first, second)
    assert first_time == 1.25
    assert second_time == 0.0
    assert len(calls) == 1
    assert stats["hits"] == 1
    assert stats["misses"] == 1


def test_deterministic_kernel_cache_never_reuses_finite_shot_draws():
    calls = []

    def compute(X1, X2=None, kernel_fn=None, n_qubits=4,
                noise_cfg=None, show_progress=True, desc="Kernel"):
        calls.append(noise_cfg.seed)
        return np.full((len(X1), len(X1)), float(len(calls))), 0.5

    cached, stats = _make_deterministic_kernel_cache(compute)
    X = np.ones((2, 4))
    noise = NISQNoiseConfig(n_shots=256, seed=1)
    first, _ = cached(X, noise_cfg=noise)
    noise.seed = 2
    second, _ = cached(X, noise_cfg=noise)

    assert not np.array_equal(first, second)
    assert calls == [1, 2]
    assert stats["bypasses_stochastic"] == 2
    assert stats["hits"] == 0
