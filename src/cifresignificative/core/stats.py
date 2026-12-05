"""Small statistics shared by studies: false-discovery control, permutation correlation, focus-unit placebo rank.

Pure functions, no I/O. Studies that still carry their own copies (sisma_marche `bh`, cesena `bh_fdr`, italy_productivity
`corr.fdr`) compute the same Benjamini-Hochberg q-values.
"""
import numpy as np
import pandas as pd


def bh(p: pd.Series) -> pd.Series:
    """Benjamini-Hochberg q-values of a family of p-values (NaN p-values are left out of the family and stay NaN)."""
    s = p.dropna().sort_values()
    if s.empty:
        return p * np.nan
    q = (s * len(s) / np.arange(1, len(s) + 1))[::-1].cummin()[::-1].clip(upper=1)
    return q.reindex(p.index)


def spearman_perm(x: pd.Series, y: pd.Series, n_perm: int = 9999, seed: int = 0) -> tuple[float, float, int]:
    """Spearman correlation of two series on their common non-missing index, with a two-sided permutation p-value.

    p = (1 + #|rho_perm| >= |rho|) / (n_perm + 1), shuffling y against x. Returns (rho, p, n)."""
    d = pd.concat([x, y], axis=1, join="inner").dropna()
    n = len(d)
    if n < 4:
        return np.nan, np.nan, n
    rx, ry = d.iloc[:, 0].rank().to_numpy(), d.iloc[:, 1].rank().to_numpy()
    rx, ry = (rx - rx.mean()) / rx.std(), (ry - ry.mean()) / ry.std()
    rho = float(np.mean(rx * ry))
    rng = np.random.default_rng(seed)
    perm = np.array([np.mean(rx * rng.permutation(ry)) for _ in range(n_perm)])
    return rho, float((1 + np.sum(np.abs(perm) >= abs(rho) - 1e-12)) / (n_perm + 1)), n


def focus_rank(values: pd.Series, focus: str, peers: list[str] | None = None, ascending: bool = False) -> dict:
    """Where the focus unit stands among its peers: value, median of the *other* units, rank (1 = highest unless ascending), n.

    The median excludes the focus unit (project rule). `peers` restricts the comparison set (default: every unit in `values`)."""
    v = values.dropna()
    if peers is not None:
        v = v[v.index.isin(peers)]
    if focus not in v.index:
        return {"value": np.nan, "median_others": float(v.median()) if len(v) else np.nan, "gap": np.nan, "rank": np.nan, "n": len(v)}
    others = v.drop(focus)
    rank = int(v.rank(ascending=ascending, method="min")[focus])
    return {"value": float(v[focus]), "median_others": float(others.median()), "gap": float(v[focus] - others.median()), "rank": rank, "n": len(v)}
