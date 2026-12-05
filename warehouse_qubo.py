"""
warehouse_qubo.py - QUBO formulation + solvers for new-warehouse site selection.

Pipeline
    City (zones, demand, candidate sites, land cost, existing warehouses)
      -> compute_model()   : site scores s_i, cannibalization o_ik, spacing conflicts
      -> build_qubo()      : upper-triangular Q so that H(x) = x^T Q x + lam*K^2
      -> solver            : exact brute force (n <= ~22), simulated annealing,
                             or a D-Wave export hook (same Q, no code change)

H(x) = -sum_i s_i x_i                      profit - cost
       + alpha * sum_{i<k} o_ik x_i x_k    cannibalization of shared catchments
       + lam   * (sum_i x_i - K)^2         build exactly K sites
       + M     * sum_{(i,k) in P} x_i x_k  forbid sites closer than min_spacing
"""
from __future__ import annotations

import argparse
import itertools
from dataclasses import dataclass

import numpy as np
from scipy.spatial.distance import cdist


# --------------------------------------------------------------------------- #
# Data containers
# --------------------------------------------------------------------------- #
@dataclass
class Params:
    K: int = 3                      # number of NEW warehouses to place
    tau: float = 3.0                # service-radius scale of the distance decay
    min_spacing: float = 2.0        # min distance between two new warehouses
    profit_per_demand: float = 1.0
    alpha: float = 0.5              # cannibalization strength
    lam: float | None = None        # cardinality penalty (auto if None)
    M: float | None = None          # spacing penalty (auto if None)


@dataclass
class City:
    sites: np.ndarray       # (n, 2) candidate locations
    zones: np.ndarray       # (m, 2) demand-zone centres
    demand: np.ndarray      # (m,)   population-based demand per zone
    land_cost: np.ndarray   # (n,)   land + build cost per candidate
    existing: np.ndarray    # (e, 2) existing warehouses


@dataclass
class Model:
    s: np.ndarray           # (n,) normalized net score
    o: np.ndarray           # (n, n) normalized overlap (symmetric, zero diagonal)
    conflict: np.ndarray    # (n, n) bool, True if pair is closer than min_spacing
    Q: np.ndarray           # (n, n) upper-triangular QUBO matrix
    offset: float           # constant dropped from the expansion (lam * K^2)
    params: Params
    revenue: np.ndarray     # raw (un-normalized) revenue per site
    scale: float


# --------------------------------------------------------------------------- #
# Synthetic city (stand-in until real population / land-cost data is plugged in)
# --------------------------------------------------------------------------- #
def make_synthetic_city(n_sites=18, grid=20, n_existing=3, tau=3.0,
                        cost_fraction=0.5, seed=0) -> City:
    rng = np.random.default_rng(seed)
    gx, gy = np.meshgrid(np.arange(grid) + 0.5, np.arange(grid) + 0.5)
    zones = np.c_[gx.ravel(), gy.ravel()]

    # a few population hotspots on top of a low background density
    hot = rng.uniform(3, grid - 3, size=(4, 2))
    demand = rng.uniform(20, 80, len(zones))
    for h in hot:
        d2 = cdist(zones, h[None])[:, 0] ** 2
        demand += rng.uniform(600, 1200) * np.exp(-d2 / (2 * 3.0 ** 2))

    sites = zones[rng.choice(len(zones), n_sites, replace=False)]
    existing = zones[rng.choice(len(zones), n_existing, replace=False)]

    # land is dearer near the demand-weighted centre
    centre = (demand[:, None] * zones).sum(0) / demand.sum()
    dist_c = np.linalg.norm(sites - centre, axis=1)
    base_rev = np.exp(-cdist(sites, zones) / tau) @ demand
    land_cost = cost_fraction * np.median(base_rev) * (0.4 + np.exp(-dist_c / 6.0))
    return City(sites, zones, demand, land_cost, existing)


# --------------------------------------------------------------------------- #
# Model building
# --------------------------------------------------------------------------- #
def compute_model(city: City, p: Params) -> Model:
    n = len(city.sites)
    if not 0 < p.K <= n:
        raise ValueError(f"K must be in 1..{n}, got {p.K}")

    W = np.exp(-cdist(city.sites, city.zones) / p.tau)               # (n, m)

    # demand already served by existing warehouses is not up for grabs
    cov = np.minimum(1.0, np.exp(-cdist(city.existing, city.zones) / p.tau).sum(0)) \
        if len(city.existing) else np.zeros(len(city.zones))
    d_eff = city.demand * (1.0 - cov)

    revenue = p.profit_per_demand * (W @ d_eff)                      # r_i
    s = revenue - city.land_cost                                     # net score
    o = p.profit_per_demand * (W * d_eff) @ W.T                      # shared catchment
    np.fill_diagonal(o, 0.0)

    scale = float(np.abs(s).max()) or 1.0                            # normalize to O(1)
    s, o = s / scale, o / scale

    conflict = cdist(city.sites, city.sites) < p.min_spacing
    np.fill_diagonal(conflict, False)

    lam = p.lam if p.lam is not None else default_lambda(s, o, p)
    M = p.M if p.M is not None else lam
    Q = build_qubo(s, o, conflict, p.K, p.alpha, lam, M)
    return Model(s, o, conflict, Q, lam * p.K ** 2,
                 Params(**{**p.__dict__, "lam": lam, "M": M}), revenue, scale)


def default_lambda(s, o, p: Params) -> float:
    """lam must exceed the biggest energy gain a single wrong flip can buy."""
    topk = np.sort(o, axis=1)[:, -p.K:].sum(axis=1)                  # worst-case overlap
    return float(1.5 * (np.abs(s) + p.alpha * topk).max())


def build_qubo(s, o, conflict, K, alpha, lam, M) -> np.ndarray:
    """Upper-triangular Q with  x^T Q x = H(x) - lam*K^2  for binary x."""
    n = len(s)
    Q = np.zeros((n, n))
    Q[np.diag_indices(n)] = -s + lam * (1 - 2 * K)                   # x_i^2 = x_i
    iu = np.triu_indices(n, 1)
    Q[iu] = (alpha * o + 2 * lam + M * conflict)[iu]
    return Q


def explicit_objective(m: Model, x: np.ndarray) -> float:
    """H(x) written out term by term - used only to test the QUBO expansion."""
    p, x = m.params, np.asarray(x, float)
    iu = np.triu_indices(len(x), 1)
    pair = np.outer(x, x)[iu]
    return float(-m.s @ x
                 + p.alpha * (m.o[iu] * pair).sum()
                 + p.lam * (x.sum() - p.K) ** 2
                 + p.M * (m.conflict[iu] * pair).sum())


def energy(Q: np.ndarray, x: np.ndarray) -> float:
    x = np.asarray(x, float)
    return float(x @ Q @ x)


# --------------------------------------------------------------------------- #
# Solvers
# --------------------------------------------------------------------------- #
def brute_force_min(Q: np.ndarray, chunk: int = 1 << 16):
    """Exact global minimum over all 2^n bitstrings (n <= ~22)."""
    n = len(Q)
    bits = np.arange(n)
    best_e, best_x = np.inf, None
    for start in range(0, 1 << n, chunk):
        ids = np.arange(start, min(start + chunk, 1 << n), dtype=np.int64)
        X = ((ids[:, None] >> bits) & 1).astype(float)
        E = ((X @ Q) * X).sum(1)
        i = int(E.argmin())
        if E[i] < best_e:
            best_e, best_x = float(E[i]), X[i].copy()
    return best_x, best_e


def best_feasible(Q: np.ndarray, K: int, max_combos: int = 2_000_000):
    """Exact optimum restricted to exactly K sites (reference answer)."""
    n = len(Q)
    from math import comb
    if comb(n, K) > max_combos:
        return None, None
    combos = np.array(list(itertools.combinations(range(n), K)))
    X = np.zeros((len(combos), n))
    np.put_along_axis(X, combos, 1.0, axis=1)
    E = ((X @ Q) * X).sum(1)
    i = int(E.argmin())
    return X[i], float(E[i])


def simulated_annealing(Q: np.ndarray, n_reads=32, sweeps=1500, seed=0):
    """Vectorized multi-restart single-flip simulated annealing for a QUBO."""
    rng = np.random.default_rng(seed)
    n = len(Q)
    diag = np.diag(Q).copy()
    off = np.triu(Q, 1)
    off = off + off.T
    X = rng.integers(0, 2, (n_reads, n)).astype(float)
    h = diag + X @ off                         # local field of every variable
    E = ((X @ Q) * X).sum(1)
    scale = np.abs(Q).max()
    for T in np.geomspace(scale, scale * 1e-3, sweeps):
        for i in rng.permutation(n):
            dE = (1 - 2 * X[:, i]) * h[:, i]
            accept = (dE <= 0) | (rng.random(n_reads) < np.exp(-np.clip(dE / T, 0, 50)))
            dx = np.where(accept, 1 - 2 * X[:, i], 0.0)
            X[:, i] += dx
            h += np.outer(dx, off[i])
            E += np.where(accept, dE, 0.0)
    order = np.argsort(E)
    return X[order], E[order]


def repair(x: np.ndarray, Q: np.ndarray, K: int) -> np.ndarray:
    """Greedy fix if a sample doesn't have exactly K sites."""
    x = x.copy()
    while x.sum() != K:
        want = 1.0 if x.sum() < K else 0.0
        cand = np.flatnonzero(x != want)
        trial = []
        for i in cand:
            y = x.copy()
            y[i] = want
            trial.append(energy(Q, y))
        x[cand[int(np.argmin(trial))]] = want
    return x


def swap_polish(x: np.ndarray, Q: np.ndarray, max_iter: int = 100) -> np.ndarray:
    """K-preserving local search: swap one chosen site with one unchosen site while it helps.
    Single-flip annealing struggles here because a swap passes through an infeasible state."""
    x = x.copy()
    cur = energy(Q, x)
    for _ in range(max_iter):
        on, off_ = np.flatnonzero(x == 1), np.flatnonzero(x == 0)
        if len(on) == 0 or len(off_) == 0:
            break
        pairs = np.array(list(itertools.product(on, off_)))
        X = np.tile(x, (len(pairs), 1))
        X[np.arange(len(pairs)), pairs[:, 0]] = 0
        X[np.arange(len(pairs)), pairs[:, 1]] = 1
        E = ((X @ Q) * X).sum(1)
        j = int(E.argmin())
        if E[j] < cur - 1e-12:
            x, cur = X[j], float(E[j])
        else:
            break
    return x


# --- quantum / hybrid hardware hooks (same Q matrix) ------------------------ #
def to_qubo_dict(Q: np.ndarray) -> dict:
    n = len(Q)
    return {(i, j): float(Q[i, j]) for i in range(n) for j in range(i, n) if Q[i, j] != 0}


def solve_dwave(Q: np.ndarray, time_limit: float = 5.0):  # needs dimod + dwave-system + Leap token
    import dimod
    from dwave.system import LeapHybridSampler
    bqm = dimod.BinaryQuadraticModel.from_qubo(to_qubo_dict(Q))
    best = LeapHybridSampler().sample(bqm, time_limit=time_limit).first
    return np.array([best.sample[i] for i in range(len(Q))], float), float(best.energy)


# --------------------------------------------------------------------------- #
# High-level API + plotting
# --------------------------------------------------------------------------- #
def solve(city: City, p: Params, method="sa", seed=0):
    m = compute_model(city, p)
    if method == "exact":
        x, _ = best_feasible(m.Q, p.K)
    else:
        X, _ = simulated_annealing(m.Q, seed=seed)
        feasible = int(X[0].sum()) == p.K            # is the raw best read already valid?
        polished = [swap_polish(repair(r, m.Q, p.K), m.Q) for r in X]
        x = min(polished, key=lambda r: energy(m.Q, r))
        return m, np.flatnonzero(x), feasible
    return m, np.flatnonzero(x), True


def plot_solution(city: City, chosen, path="solution.png"):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    g = int(round(len(city.zones) ** 0.5))
    fig, ax = plt.subplots(figsize=(7, 6))
    im = ax.imshow(city.demand.reshape(g, g), origin="lower", extent=(0, g, 0, g), cmap="YlOrRd")
    plt.colorbar(im, ax=ax, label="demand (population-based)")
    ax.scatter(*city.sites.T, c="grey", s=25, label="candidate sites")
    ax.scatter(*city.existing.T, marker="s", c="blue", s=90, label="existing warehouses")
    ax.scatter(*city.sites[chosen].T, marker="*", c="lime", edgecolors="k", s=350, label="NEW (selected)")
    ax.legend(loc="upper right", fontsize=8)
    ax.set_title("QUBO warehouse placement")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


# --------------------------------------------------------------------------- #
# Self-test + demo
# --------------------------------------------------------------------------- #
def selftest(seed=0):
    """QUBO expansion must equal the explicit objective for ANY bitstring."""
    city = make_synthetic_city(n_sites=14, seed=seed)
    m = compute_model(city, Params(K=3))
    rng = np.random.default_rng(1)
    for _ in range(200):
        x = rng.integers(0, 2, len(m.s)).astype(float)
        assert abs(explicit_objective(m, x) - (energy(m.Q, x) + m.offset)) < 1e-9
    xg, _ = brute_force_min(m.Q)
    assert int(xg.sum()) == 3, "penalty too weak: global minimum is not K sites"
    assert not any(m.conflict[i, k] for i, k in itertools.combinations(np.flatnonzero(xg), 2))
    print("selftest OK: QUBO == explicit objective; global min has K sites, no spacing violations")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n-sites", type=int, default=18)
    ap.add_argument("--K", type=int, default=3)
    ap.add_argument("--alpha", type=float, default=0.5)
    ap.add_argument("--tau", type=float, default=3.0)
    ap.add_argument("--min-spacing", type=float, default=2.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="solution.png")
    a = ap.parse_args()

    selftest()
    city = make_synthetic_city(a.n_sites, tau=a.tau, seed=a.seed)
    p = Params(K=a.K, alpha=a.alpha, tau=a.tau, min_spacing=a.min_spacing)
    m, chosen, feasible = solve(city, p, method="sa", seed=a.seed)
    print(f"\nn={a.n_sites} variables, K={a.K}, lam={m.params.lam:.2f}")
    print(f"SA picks sites {chosen.tolist()} (feasible before repair: {feasible})")
    for i in chosen:
        print(f"  site {i:3d} at {city.sites[i]}  revenue={m.revenue[i]:9.0f}  cost={city.land_cost[i]:9.0f}")

    x_sa = np.zeros(a.n_sites)
    x_sa[chosen] = 1
    xo, eo = best_feasible(m.Q, a.K)
    if xo is not None:
        gap = energy(m.Q, x_sa) - eo
        print(f"exact optimum (K-feasible): {np.flatnonzero(xo).tolist()}  energy gap of SA = {gap:.6f}")
    plot_solution(city, chosen, a.out)
    print(f"map saved to {a.out}")


if __name__ == "__main__":
    main()
