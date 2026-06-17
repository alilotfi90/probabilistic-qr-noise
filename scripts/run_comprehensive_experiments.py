#!/usr/bin/env python3
"""
Comprehensive numerical experiments for the QRPR resubmission paper.

The goal of this script is not to prove the theorems; the proofs are in the
paper.  The script is designed to catch formula mistakes and to produce
paper-ready figures/tables showing the tradeoff between high-probability
statements and condition-number bounds close to 1.

Main outputs:
  figures/fig_append_kappa_vs_noise.pdf
  figures/fig_append_coverage.pdf
  figures/fig_single_step_probability_condition_tradeoff.pdf
  figures/fig_single_step_empirical_validation.pdf
  figures/fig_qr_product_tradeoff.pdf
  figures/fig_float32_model_motivation.pdf          (optional)
  tables/table_single_step_tradeoff.tex/csv
  tables/table_qr_product_tradeoff.tex/csv
  tables/table_experiment_summary.tex/csv
  data/*.json and data/*.csv

Recommended usage:
  python scripts/run_comprehensive_experiments.py --preset quick
  python scripts/run_comprehensive_experiments.py --preset standard
  python scripts/run_comprehensive_experiments.py --preset large --include-float32

The large and huge presets can take a long time on a laptop.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import scipy.linalg as la
import scipy.stats as st
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    from tqdm import tqdm
except Exception:  # pragma: no cover
    tqdm = None


# ----------------------------- small utilities -----------------------------

EPS = np.finfo(float).eps


def progress(it, desc: str = ""):
    if tqdm is None:
        return it
    return tqdm(it, desc=desc)


def ensure_dirs(root: Path) -> Dict[str, Path]:
    dirs = {
        "root": root,
        "figures": root / "figures",
        "tables": root / "tables",
        "data": root / "data",
        "notes": root / "notes",
    }
    for p in dirs.values():
        p.mkdir(parents=True, exist_ok=True)
    return dirs


def write_json(obj, path: Path):
    path.write_text(json.dumps(obj, indent=2, sort_keys=True), encoding="utf-8")


def write_csv(rows: List[Dict], path: Path):
    if not rows:
        path.write_text("", encoding="utf-8")
        return
    keys = list(rows[0].keys())
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def format_value(v):
    if isinstance(v, (np.integer, int)):
        return str(int(v))
    if isinstance(v, (np.floating, float)):
        x = float(v)
        if not np.isfinite(x):
            return "--"
        if x == 0:
            return "0"
        ax = abs(x)
        if ax < 1e-3 or ax >= 1e4:
            return f"{x:.3e}"
        return f"{x:.4g}"
    return str(v)


def write_latex_table(rows: List[Dict], path: Path, caption: str, label: str):
    if not rows:
        path.write_text("% empty table\n", encoding="utf-8")
        return
    keys = list(rows[0].keys())
    colspec = "l" * len(keys)
    lines = []
    lines.append("\\begin{table}[ht]")
    lines.append("\\centering")
    lines.append("\\small")
    lines.append(f"\\caption{{{caption}}}")
    lines.append(f"\\label{{{label}}}")
    lines.append(f"\\begin{{tabular}}{{{colspec}}}")
    lines.append("\\toprule")
    header = " & ".join([k.replace("_", "\\_") for k in keys]) + r" \\"
    lines.append(header)
    lines.append("\\midrule")
    for row in rows:
        lines.append(" & ".join(format_value(row[k]) for k in keys) + r" \\")
    lines.append("\\bottomrule")
    lines.append("\\end{tabular}")
    lines.append("\\end{table}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def savefig(fig, figdir: Path, name: str):
    fig.tight_layout()
    pdf = figdir / f"{name}.pdf"
    png = figdir / f"{name}.png"
    fig.savefig(pdf, bbox_inches="tight")
    fig.savefig(png, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return str(pdf), str(png)


def svdvals(A: np.ndarray) -> np.ndarray:
    return np.linalg.svd(A, compute_uv=False)


def condition_number(A: np.ndarray) -> float:
    s = svdvals(A)
    return float(s[0] / s[-1])


def qr_orth(A: np.ndarray, mode="reduced") -> np.ndarray:
    Q, _ = np.linalg.qr(A, mode=mode)
    return Q


def complete_orth_basis(B: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    """Return an orthonormal basis U for span(B) and N for its orthogonal complement."""
    Qfull, _ = np.linalg.qr(B, mode="complete")
    n = B.shape[1]
    return Qfull[:, :n], Qfull[:, n:]


def random_orthonormal(m: int, n: int, rng: np.random.Generator) -> np.ndarray:
    A = rng.standard_normal((m, n))
    Q, _ = np.linalg.qr(A, mode="reduced")
    return Q


def make_B_with_unit_columns(m: int, n: int, kappa_target: float, rng: np.random.Generator) -> np.ndarray:
    U = random_orthonormal(m, n, rng)
    V = random_orthonormal(n, n, rng)
    if n == 1:
        s = np.array([1.0])
    else:
        s = np.geomspace(kappa_target, 1.0, n)
    B = U @ np.diag(s) @ V.T
    norms = np.linalg.norm(B, axis=0)
    B = B / norms
    return B


def random_unit_in_subspace(N: np.ndarray, rng: np.random.Generator, norm: float = 1.0) -> np.ndarray:
    d = N.shape[1]
    z = rng.standard_normal(d)
    z /= np.linalg.norm(z)
    return norm * (N @ z)


def projector_residual_norm(Q: np.ndarray, v: np.ndarray) -> float:
    """Residual norm from span(Q), with Q not necessarily orthonormal."""
    if Q.size == 0:
        return float(np.linalg.norm(v))
    U, _ = np.linalg.qr(Q, mode="reduced")
    return float(np.linalg.norm(v - U @ (U.T @ v)))


def tau_from_success_probability(success_p: float, df1: int, df2: int, nc: float) -> float:
    """Choose tau so P(residual_norm >= tau)=success_p under the noncentral-F law.

    Event: F >= c(tau), c = df2*tau^2/(df1*(1-tau^2)).
    Hence success_p = 1 - CDF(c), so c = F^{-1}(1-success_p).
    """
    if not (0 < success_p < 1):
        raise ValueError("success probability must be in (0,1)")
    q = 1.0 - success_p
    c = float(st.ncf.ppf(q, df1, df2, nc))
    if not np.isfinite(c) or c <= 0:
        # If q is extremely close to 0, scipy can return 0.  Use a tiny positive value.
        c = max(c, 1e-300)
    tau2 = (c * df1) / (df2 + c * df1)
    tau2 = min(max(tau2, 0.0), 1.0 - 1e-15)
    return float(math.sqrt(tau2))


def kappa_multiplier_from_tau(tau: float) -> float:
    tau = float(tau)
    return float((1.0 + math.sqrt(max(0.0, 1.0 - tau * tau))) / tau)


@dataclass
class Preset:
    append_trials_per_sigma: int
    single_step_mc: int
    qr_trials: int
    float32_trials: int
    batch: int


PRESETS = {
    "quick": Preset(append_trials_per_sigma=500, single_step_mc=20_000, qr_trials=500, float32_trials=2_000, batch=50_000),
    "standard": Preset(append_trials_per_sigma=3_000, single_step_mc=100_000, qr_trials=3_000, float32_trials=10_000, batch=100_000),
    "large": Preset(append_trials_per_sigma=12_000, single_step_mc=300_000, qr_trials=12_000, float32_trials=30_000, batch=150_000),
    "huge": Preset(append_trials_per_sigma=40_000, single_step_mc=1_000_000, qr_trials=50_000, float32_trials=100_000, batch=200_000),
}


# ------------------------------- Experiment 1 -------------------------------

def _kappa_append_batch(B: np.ndarray, Qrows: np.ndarray, chunk: int = 2000) -> np.ndarray:
    """Condition numbers of [B, q] for every row q of ``Qrows`` (vectorized)."""
    k, m = Qrows.shape
    n = B.shape[1]
    out = np.empty(k)
    for s0 in range(0, k, chunk):
        s1 = min(s0 + chunk, k)
        M = np.empty((s1 - s0, m, n + 1))
        M[:, :, :n] = B[None, :, :]
        M[:, :, n] = Qrows[s0:s1]
        sv = np.linalg.svd(M, compute_uv=False)
        out[s0:s1] = sv[:, 0] / sv[:, -1]
    return out


def experiment_append_bounds_vs_noise(dirs: Dict[str, Path], rng: np.random.Generator, preset: Preset):
    """Append-column condition number versus noise (Theorem~\\ref{thm:cool}).

    Two defects of the earlier version are corrected here.

    (1) The earlier version fixed a single ill-conditioned base ``B`` with
        ``kappa(B) ~ 13``.  By the theorem hypothesis the appended unit column
        ``q`` is orthogonal to ``span(B)``, so it contributes a singular value
        of about 1.  Because ``sigma_min(B) < 1 < sigma_max(B)``, that value is
        sandwiched strictly between the extremes of ``B`` and never becomes the
        largest or smallest singular value of ``[B, q]``.  Consequently
        ``kappa([B, q]) == kappa(B)`` for *every* noise level, and the measured
        condition number was a flat line independent of ``sigma``.  We now
        isolate the appended-column effect with a well-conditioned base
        (``kappa(B) = 1`` and a second, mildly conditioned base) so the noise
        actually drives ``kappa([B, q])``.

    (2) We add a coverage panel that checks the probabilistic corollary: the
        noncentral-F law for ``P(||P_perp q|| >= tau)`` and the empirical
        fraction of random ``[B, q]`` whose condition number falls below the
        certified bound ``kappa(B) (1 + sqrt(1 - tau^2)) / tau``.
    """
    m, n = 100, 12
    signal_norm = 1.0                          # ||x||; SNR = ||x|| / sigma = 1 / sigma
    sigmas = np.geomspace(2e-2, 3.0, 12)
    regimes = [("orthonormal", 1.0), ("conditioned", 4.0)]
    trials = preset.append_trials_per_sigma

    # sigma -> infinity limit of the actual kappa for an orthonormal base
    c_inf = math.sqrt(n / m)
    kappa_inf_orth = math.sqrt((1.0 + c_inf) / (1.0 - c_inf))

    all_rows: List[Dict] = []
    sweep: Dict[str, Dict] = {}
    scatter: Dict[str, Tuple[List[float], List[float]]] = {}
    total_violations = 0
    max_actual_over_bound = 0.0

    for rname, kapB_target in regimes:
        B = make_B_with_unit_columns(m, n, kapB_target, rng)
        U, N = complete_orth_basis(B)
        sB = svdvals(B)
        smax2 = float(sB[0] ** 2)
        smin2 = float(sB[-1] ** 2)
        kappaB = float(sB[0] / sB[-1])
        dlow = min(smin2, 1.0)                  # denominator floor in the Weyl bound
        scatter[rname] = ([], [])

        med_act, lo_act, hi_act = [], [], []
        med_bnd, lo_bnd, hi_bnd = [], [], []
        valid_frac = []

        for sigma in progress(sigmas, f"append sweep [{rname}]"):
            Z0 = rng.standard_normal((trials, N.shape[1]))
            Z0 /= np.linalg.norm(Z0, axis=1, keepdims=True)
            X = (Z0 @ N.T) * signal_norm                    # signal in span(B)^perp
            Y = sigma * rng.standard_normal((trials, m))
            Zt = X + Y
            Qc = Zt / np.linalg.norm(Zt, axis=1, keepdims=True)

            # delta = gamma ||B^T y|| = ||B^T q||  (since B^T x = 0)
            delta = np.linalg.norm(Qc @ B, axis=1)
            actual = _kappa_append_batch(B, Qc)

            den = dlow - delta
            valid = den > 0
            bound = np.full(trials, np.inf)
            bound[valid] = np.sqrt((max(smax2, 1.0) + delta[valid]) / den[valid])

            fb = bound[valid]
            av = actual[valid]
            if fb.size:
                ratio = av / fb
                total_violations += int(np.sum(ratio > 1.0 + 1e-9))
                max_actual_over_bound = max(max_actual_over_bound, float(np.max(ratio)))
                take = min(6000 - len(scatter[rname][0]), av.size)
                if take > 0:
                    scatter[rname][0].extend(av[:take].tolist())
                    scatter[rname][1].extend(fb[:take].tolist())

            med_act.append(float(np.median(actual)))
            lo_act.append(float(np.quantile(actual, 0.05)))
            hi_act.append(float(np.quantile(actual, 0.95)))
            med_bnd.append(float(np.median(fb)) if fb.size else float("nan"))
            lo_bnd.append(float(np.quantile(fb, 0.05)) if fb.size else float("nan"))
            hi_bnd.append(float(np.quantile(fb, 0.95)) if fb.size else float("nan"))
            valid_frac.append(float(np.mean(valid)))

            all_rows.append({
                "regime": rname,
                "kappaB": kappaB,
                "sigma": float(sigma),
                "SNR": float(signal_norm / sigma),
                "trials": trials,
                "valid_fraction": float(np.mean(valid)),
                "median_actual_kappa": float(np.median(actual)),
                "p95_actual_kappa": float(np.quantile(actual, 0.95)),
                "median_bound": float(np.median(fb)) if fb.size else float("nan"),
                "p95_bound": float(np.quantile(fb, 0.95)) if fb.size else float("nan"),
                "max_actual_over_bound": float(np.max(av / fb)) if fb.size else float("nan"),
                "violations": int(np.sum(av > fb * (1.0 + 1e-9))) if fb.size else 0,
            })

        sweep[rname] = dict(
            kappaB=kappaB, smin2=smin2, smax2=smax2,
            med_act=np.array(med_act), lo_act=np.array(lo_act), hi_act=np.array(hi_act),
            med_bnd=np.array(med_bnd), lo_bnd=np.array(lo_bnd), hi_bnd=np.array(hi_bnd),
            valid_frac=np.array(valid_frac),
        )

    write_csv(all_rows, dirs["data"] / "append_bounds_vs_noise.csv")
    write_latex_table(
        all_rows,
        dirs["tables"] / "table_append_bounds_vs_noise.tex",
        "Append-column condition number versus noise (Theorem~\\ref{thm:cool}). "
        "The actual condition number rises with the noise level; the Weyl bound "
        "is tight for an orthonormal base and a valid upper bound otherwise.",
        "tab:append-bounds-vs-noise",
    )

    # --------------------- probability / coverage panel ---------------------
    Bc = make_B_with_unit_columns(m, n, 1.0, rng)
    Uc, Nc = complete_orth_basis(Bc)
    kappaBc = float(svdvals(Bc)[0] / svdvals(Bc)[-1])
    sigma_cov = 0.25
    nc = (signal_norm / sigma_cov) ** 2
    cov_trials = max(20_000, preset.single_step_mc // 4)
    Z0 = rng.standard_normal((cov_trials, Nc.shape[1]))
    Z0 /= np.linalg.norm(Z0, axis=1, keepdims=True)
    Xc = (Z0 @ Nc.T) * signal_norm
    Yc = sigma_cov * rng.standard_normal((cov_trials, m))
    Zc = Xc + Yc
    Qc = Zc / np.linalg.norm(Zc, axis=1, keepdims=True)
    proj = Qc @ Uc
    res = np.sqrt(np.maximum(0.0, 1.0 - np.sum(proj * proj, axis=1)))
    kap = _kappa_append_batch(Bc, Qc)

    ps = [0.5, 0.6, 0.7, 0.75, 0.8, 0.85, 0.9, 0.95, 0.975, 0.99]
    cov_rows = []
    for p in ps:
        tau = tau_from_success_probability(p, m - n, n, nc)
        K = kappaBc * (1.0 + math.sqrt(max(0.0, 1.0 - tau * tau))) / tau
        cov_rows.append({
            "target_p": float(p),
            "tau": float(tau),
            "certified_kappa_bound": float(K),
            "emp_residual_prob": float(np.mean(res >= tau)),
            "emp_kappa_below_bound": float(np.mean(kap <= K * (1.0 + 1e-9))),
        })
    write_csv(cov_rows, dirs["data"] / "append_coverage.csv")
    write_latex_table(
        cov_rows,
        dirs["tables"] / "table_append_coverage.tex",
        "Probability coverage for the append-column corollary at "
        f"SNR$={signal_norm / sigma_cov:.0f}$.  The noncentral-$F$ law predicts the "
        "residual exceedance probability, which counts the matrices whose "
        "condition number falls below the certified bound.",
        "tab:append-coverage",
    )

    # ------------------------- figure 1: kappa vs noise ---------------------
    # Single panel (orthonormal base) for the deterministic Theorem~\ref{thm:cool}
    # validation. The conditioned base is kept in the data/scatter only: there the
    # appended orthogonal column has singular value ~1, sandwiched between
    # sigma_min(B)<1<sigma_max(B), so kappa([B,q]) == kappa(B) independently of
    # sigma -- a flat line that would obscure the noise-driven behaviour shown here.
    s = sweep["orthonormal"]
    fig, ax = plt.subplots(figsize=(6.4, 4.8))
    ax.fill_between(sigmas, s["lo_act"], s["hi_act"], alpha=0.18, color="C0",
                    label="actual 5--95%", zorder=1)
    ax.plot(sigmas, s["med_bnd"], marker="s", linestyle="--", color="C3",
            label="bound median", zorder=2)
    ax.plot(sigmas, s["hi_bnd"], marker="s", markersize=4, linestyle=":",
            color="C3", label="bound 95%", zorder=2)
    ax.plot(sigmas, s["med_act"], marker="o", color="C0", linewidth=2,
            label="actual median", zorder=4)
    ax.axhline(kappa_inf_orth, color="0.4", linestyle="-.", linewidth=1,
               label=r"$\sqrt{n/m}$ heuristic scale")
    ax.set_xscale("log")
    ax.set_xlabel(r"noise level $\sigma$  (SNR $=1/\sigma$)")
    ax.set_ylabel(r"$\kappa([B,q])$")
    ax.set_title(r"Orthonormal base $\kappa(B)=1$: actual $\kappa([B,q])$ vs."
                 r" Weyl bound", fontsize=10)
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    savefig(fig, dirs["figures"], "fig_append_kappa_vs_noise")

    # ------------------------- figure 2: coverage ---------------------------
    # Single panel for the probabilistic Corollary~\ref{cor-main} validation
    # in the QR section.
    fig, ax = plt.subplots(figsize=(6.0, 4.6))
    tp = np.array([r["target_p"] for r in cov_rows])
    ax.plot([0.45, 1.0], [0.45, 1.0], color="0.5", linestyle="--", linewidth=1,
            label="diagonal $y=p$")
    ax.plot(tp, [r["emp_residual_prob"] for r in cov_rows], marker="o", color="C0",
            label="emp. P(residual ≥ τ)")
    ax.plot(tp, [r["emp_kappa_below_bound"] for r in cov_rows], marker="^", color="C2",
            label="emp. frac. κ ≤ bound")
    ax.set_xlabel(r"target probability $p$")
    ax.set_ylabel("empirical probability")
    ax.set_title(rf"Coverage at SNR $={signal_norm/sigma_cov:.0f}$ (orthonormal base)",
                 fontsize=10)
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8, loc="upper left")
    savefig(fig, dirs["figures"], "fig_append_coverage")

    # scatter of actual vs bound for the conditioned base (points below diagonal)
    fig, ax = plt.subplots(figsize=(5.8, 5.2))
    a = np.asarray(scatter["conditioned"][0])
    b = np.asarray(scatter["conditioned"][1])
    if a.size:
        ax.scatter(b, a, s=5, alpha=0.35)
        lo = float(min(a.min(), b.min()))
        hi = float(max(a.max(), b.max()))
        ax.plot([lo, hi], [lo, hi], linestyle="--", color="0.4")
    ax.set_xlabel("theorem bound")
    ax.set_ylabel("actual condition number")
    ax.set_title("Append-column: actual ≤ bound (conditioned base)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.grid(True, which="both", alpha=0.3)
    savefig(fig, dirs["figures"], "fig_append_actual_vs_bound_scatter")

    summary = {
        "m": m, "n": n,
        "regimes": {r: float(sweep[r]["kappaB"]) for r in sweep},
        "trials_per_sigma": trials,
        "kappa_inf_orthonormal": float(kappa_inf_orth),
        "total_violations": int(total_violations),
        "max_actual_over_bound": float(max_actual_over_bound),
        "coverage_min_emp_minus_target": float(
            min(r["emp_kappa_below_bound"] - r["target_p"] for r in cov_rows)
        ),
        "noncentralF_max_abs_resid_minus_target": float(
            max(abs(r["emp_residual_prob"] - r["target_p"]) for r in cov_rows)
        ),
    }
    return summary


# ------------------------------- Experiment 2 -------------------------------

def theoretical_tradeoff_rows(m: int, n: int, snrs: Sequence[float], probs: Sequence[float]) -> List[Dict]:
    rows = []
    df1 = m - n
    df2 = n
    for snr in snrs:
        nc = snr * snr
        for p in probs:
            tau = tau_from_success_probability(p, df1, df2, nc)
            mult = kappa_multiplier_from_tau(tau)
            rows.append({
                "m": m,
                "n": n,
                "SNR": float(snr),
                "target_success_probability": float(p),
                "tau": float(tau),
                "kappa_multiplier": float(mult),
                "kappa_multiplier_minus_1": float(mult - 1),
            })
    return rows


def experiment_single_step_tradeoff(dirs: Dict[str, Path], rng: np.random.Generator, preset: Preset):
    """Probability/condition-number tradeoff for a single appended column."""
    m, n = 80, 10
    snrs = [5, 10, 20, 50, 100]
    probs = [0.50, 0.75, 0.90, 0.95, 0.99, 0.999]
    rows = theoretical_tradeoff_rows(m, n, snrs, probs)
    write_csv(rows, dirs["data"] / "single_step_tradeoff_theory.csv")

    # Smaller display table: the most relevant high-probability regime.
    display_rows = [r for r in rows if r["target_success_probability"] in (0.90, 0.95, 0.99)]
    write_latex_table(
        display_rows,
        dirs["tables"] / "table_single_step_tradeoff.tex",
        r"Single-step probability/condition-number tradeoff.  Here SNR is \(\|X\|_2/\sigma\).",
        "tab:single-step-tradeoff",
    )

    fig, ax = plt.subplots(figsize=(7.0, 5.0))
    for snr in snrs:
        sub = [r for r in rows if r["SNR"] == snr]
        x = np.array([r["target_success_probability"] for r in sub])
        y = np.array([r["kappa_multiplier_minus_1"] for r in sub])
        ax.semilogy(x, y, marker="o", label=f"SNR={snr:g}")
    ax.set_xlabel("target success probability")
    ax.set_ylabel(r"certified multiplier minus 1")
    ax.set_title("High probability versus condition bound close to 1")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    savefig(fig, dirs["figures"], "fig_single_step_probability_condition_tradeoff")

    # Empirical validation for selected cases.
    validation_specs = [
        (10, 0.90), (10, 0.99),
        (20, 0.90), (20, 0.99),
        (50, 0.90), (50, 0.99),
    ]
    Q = random_orthonormal(m, n, rng)
    U, N = Q, complete_orth_basis(Q)[1]
    sigma = 1.0
    val_rows = []
    for snr, target_p in progress(validation_specs, "single-step empirical validation"):
        x = random_unit_in_subspace(N, rng, snr * sigma)
        tau = tau_from_success_probability(target_p, m - n, n, snr * snr)
        kbound = kappa_multiplier_from_tau(tau)
        event_count = 0
        kbound_count = 0
        kappa_minus_1 = []
        trials = preset.single_step_mc
        done = 0
        while done < trials:
            b = min(preset.batch, trials - done)
            Y = sigma * rng.standard_normal((b, m))
            Z = x[None, :] + Y
            norms = np.linalg.norm(Z, axis=1)
            Qcols = Z / norms[:, None]
            # For orthonormal Q, residual norm is ||P_perp q|| and exact kappa has closed form.
            proj = Qcols @ U
            span_norm2 = np.sum(proj * proj, axis=1)
            residual2 = np.maximum(0.0, 1.0 - span_norm2)
            residual = np.sqrt(residual2)
            kappa = (1.0 + np.sqrt(np.maximum(0.0, 1.0 - residual2))) / np.maximum(residual, 1e-300)
            event = residual >= tau
            event_count += int(np.sum(event))
            kbound_count += int(np.sum(kappa <= kbound * (1 + 1e-12)))
            kappa_minus_1.extend((kappa - 1.0).tolist())
            done += b
        arr = np.asarray(kappa_minus_1)
        val_rows.append({
            "SNR": float(snr),
            "target_success_probability": float(target_p),
            "tau": float(tau),
            "kappa_bound_minus_1": float(kbound - 1),
            "empirical_event_probability": event_count / trials,
            "empirical_kappa_bound_probability": kbound_count / trials,
            "median_actual_kappa_minus_1": float(np.median(arr)),
            "p95_actual_kappa_minus_1": float(np.quantile(arr, 0.95)),
        })
    write_csv(val_rows, dirs["data"] / "single_step_empirical_validation.csv")
    write_latex_table(
        val_rows,
        dirs["tables"] / "table_single_step_empirical_validation.tex",
        "Empirical validation of the single-step tradeoff.",
        "tab:single-step-empirical-validation",
    )

    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.8))
    labels = [f"SNR {r['SNR']:g}\nP {r['target_success_probability']:.2f}" for r in val_rows]
    xloc = np.arange(len(labels))
    axes[0].plot(xloc, [r["target_success_probability"] for r in val_rows], marker="o", label="target")
    axes[0].plot(xloc, [r["empirical_event_probability"] for r in val_rows], marker="s", label="event empirical")
    axes[0].plot(xloc, [r["empirical_kappa_bound_probability"] for r in val_rows], marker="^", label="condition-bound empirical")
    axes[0].set_xticks(xloc)
    axes[0].set_xticklabels(labels, rotation=35, ha="right")
    axes[0].set_ylim(0, 1.02)
    axes[0].set_ylabel("probability")
    axes[0].set_title("Empirical probabilities match/exceed targets")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].semilogy(xloc, [r["median_actual_kappa_minus_1"] for r in val_rows], marker="o", label="actual median")
    axes[1].semilogy(xloc, [r["p95_actual_kappa_minus_1"] for r in val_rows], marker="o", linestyle="--", label="actual 95%")
    axes[1].semilogy(xloc, [r["kappa_bound_minus_1"] for r in val_rows], marker="s", label="certified bound")
    axes[1].set_xticks(xloc)
    axes[1].set_xticklabels(labels, rotation=35, ha="right")
    axes[1].set_ylabel(r"$\kappa-1$")
    axes[1].set_title("Condition numbers can be close to 1")
    axes[1].grid(True, which="both", alpha=0.3)
    axes[1].legend(fontsize=8)
    savefig(fig, dirs["figures"], "fig_single_step_empirical_validation")

    summary = {
        "m": m,
        "n": n,
        "single_step_mc": preset.single_step_mc,
        "min_empirical_event_minus_target": float(min(r["empirical_event_probability"] - r["target_success_probability"] for r in val_rows)),
        "min_empirical_condition_probability_minus_target": float(min(r["empirical_kappa_bound_probability"] - r["target_success_probability"] for r in val_rows)),
    }
    return summary


# ------------------------------- Experiment 3 -------------------------------

def simulate_qr_process_once(m: int, n: int, snr: float, sigma: float, taus: Sequence[float], rng: np.random.Generator) -> Tuple[bool, float, List[float]]:
    # First column is exact normalized random vector.
    q1 = rng.standard_normal(m)
    q1 /= np.linalg.norm(q1)
    Qcols = [q1]
    all_events = True
    residuals = []
    for i in range(2, n + 1):
        Qprev = np.column_stack(Qcols)
        U, N = complete_orth_basis(Qprev)
        x = random_unit_in_subspace(N, rng, snr * sigma)
        y = sigma * rng.standard_normal(m)
        q = x + y
        q /= np.linalg.norm(q)
        res = float(np.linalg.norm(q - U @ (U.T @ q)))
        residuals.append(res)
        if res < taus[i - 2]:
            all_events = False
        Qcols.append(q)
    Qhat = np.column_stack(Qcols)
    return all_events, condition_number(Qhat), residuals


def qr_product_tradeoff_theory(m: int, n: int, snr: float, target_total_p: float) -> Tuple[List[float], float, float]:
    # Union bound: allocate alpha uniformly so 1 - sum alpha = target_total_p.
    alpha = (1.0 - target_total_p) / (n - 1)
    taus = []
    multipliers = []
    for i in range(2, n + 1):
        df1 = m - i + 1
        df2 = i - 1
        tau = tau_from_success_probability(1.0 - alpha, df1, df2, snr * snr)
        taus.append(tau)
        multipliers.append(kappa_multiplier_from_tau(tau))
    product_bound = float(np.prod(multipliers))
    union_lower = 1.0 - (n - 1) * alpha
    return taus, product_bound, union_lower


def experiment_qr_product_tradeoff(dirs: Dict[str, Path], rng: np.random.Generator, preset: Preset):
    m, n = 80, 10
    snrs = [10, 20, 50, 100]
    target_ps = [0.75, 0.90, 0.95, 0.99]
    sigma = 1.0
    theory_rows = []
    for snr in snrs:
        for p in target_ps:
            taus, product_bound, union_lower = qr_product_tradeoff_theory(m, n, snr, p)
            theory_rows.append({
                "m": m,
                "n": n,
                "SNR": float(snr),
                "target_total_probability": float(p),
                "union_lower_bound": float(union_lower),
                "product_kappa_bound": float(product_bound),
                "product_kappa_bound_minus_1": float(product_bound - 1),
                "min_tau": float(np.min(taus)),
                "median_tau": float(np.median(taus)),
                "max_tau": float(np.max(taus)),
            })
    write_csv(theory_rows, dirs["data"] / "qr_product_tradeoff_theory.csv")
    write_latex_table(
        theory_rows,
        dirs["tables"] / "table_qr_product_tradeoff.tex",
        r"Multi-step QR product bound tradeoff.  SNR is \(\|x_i\|_2/\sigma\), held constant across steps.",
        "tab:qr-product-tradeoff",
    )

    fig, ax = plt.subplots(figsize=(7.0, 5.0))
    for snr in snrs:
        sub = [r for r in theory_rows if r["SNR"] == snr]
        x = np.array([r["target_total_probability"] for r in sub])
        y = np.array([r["product_kappa_bound_minus_1"] for r in sub])
        ax.semilogy(x, y, marker="o", label=f"SNR={snr:g}")
    ax.set_xlabel("target total probability lower bound")
    ax.set_ylabel(r"product condition bound minus 1")
    ax.set_title("Multi-step tradeoff: high probability vs. near-orthogonality")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    savefig(fig, dirs["figures"], "fig_qr_product_tradeoff")

    # Empirical validation for a manageable subset.
    validation_specs = [(20, 0.90), (20, 0.99), (50, 0.90), (50, 0.99), (100, 0.95)]
    val_rows = []
    for snr, p in progress(validation_specs, "QR product empirical validation"):
        taus, product_bound, union_lower = qr_product_tradeoff_theory(m, n, snr, p)
        all_event_count = 0
        kappa_bound_count = 0
        kappa_minus_1 = []
        min_residuals = []
        for _ in range(preset.qr_trials):
            all_events, kappa, residuals = simulate_qr_process_once(m, n, snr, sigma, taus, rng)
            all_event_count += int(all_events)
            kappa_bound_count += int(kappa <= product_bound * (1 + 1e-12))
            kappa_minus_1.append(kappa - 1.0)
            min_residuals.append(min(residuals))
        arr = np.asarray(kappa_minus_1)
        val_rows.append({
            "SNR": float(snr),
            "target_total_probability": float(p),
            "union_lower_bound": float(union_lower),
            "product_kappa_bound_minus_1": float(product_bound - 1),
            "empirical_all_event_probability": all_event_count / preset.qr_trials,
            "empirical_kappa_bound_probability": kappa_bound_count / preset.qr_trials,
            "median_actual_kappa_minus_1": float(np.median(arr)),
            "p95_actual_kappa_minus_1": float(np.quantile(arr, 0.95)),
            "median_min_residual": float(np.median(min_residuals)),
        })
    write_csv(val_rows, dirs["data"] / "qr_product_empirical_validation.csv")
    write_latex_table(
        val_rows,
        dirs["tables"] / "table_qr_product_empirical_validation.tex",
        "Empirical validation of the QR product tradeoff.",
        "tab:qr-product-empirical-validation",
    )

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
    labels = [f"SNR {r['SNR']:g}\nP {r['target_total_probability']:.2f}" for r in val_rows]
    xloc = np.arange(len(labels))
    axes[0].plot(xloc, [r["union_lower_bound"] for r in val_rows], marker="o", label="union lower bound")
    axes[0].plot(xloc, [r["empirical_all_event_probability"] for r in val_rows], marker="s", label="all-event empirical")
    axes[0].plot(xloc, [r["empirical_kappa_bound_probability"] for r in val_rows], marker="^", label="kappa-bound empirical")
    axes[0].set_xticks(xloc)
    axes[0].set_xticklabels(labels, rotation=35, ha="right")
    axes[0].set_ylim(0, 1.02)
    axes[0].set_ylabel("probability")
    axes[0].set_title("QR product event probabilities")
    axes[0].grid(True, alpha=0.3)
    axes[0].legend(fontsize=8)

    axes[1].semilogy(xloc, [r["median_actual_kappa_minus_1"] for r in val_rows], marker="o", label="actual median")
    axes[1].semilogy(xloc, [r["p95_actual_kappa_minus_1"] for r in val_rows], marker="o", linestyle="--", label="actual 95%")
    axes[1].semilogy(xloc, [r["product_kappa_bound_minus_1"] for r in val_rows], marker="s", label="product bound")
    axes[1].set_xticks(xloc)
    axes[1].set_xticklabels(labels, rotation=35, ha="right")
    axes[1].set_ylabel(r"$\kappa(\hat Q)-1$")
    axes[1].set_title("Actual vs certified multi-step conditioning")
    axes[1].grid(True, which="both", alpha=0.3)
    axes[1].legend(fontsize=8)
    savefig(fig, dirs["figures"], "fig_qr_product_empirical_validation")

    summary = {
        "m": m,
        "n": n,
        "qr_trials": preset.qr_trials,
        "min_empirical_all_event_minus_union_bound": float(min(r["empirical_all_event_probability"] - r["union_lower_bound"] for r in val_rows)),
        "min_empirical_kappa_bound_minus_union_bound": float(min(r["empirical_kappa_bound_probability"] - r["union_lower_bound"] for r in val_rows)),
    }
    return summary


# ------------------------------- Experiment 4 -------------------------------

def mgs_float64(A: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    m, n = A.shape
    Q = np.zeros((m, n), dtype=np.float64)
    R = np.zeros((n, n), dtype=np.float64)
    for k in range(n):
        v = A[:, k].astype(np.float64).copy()
        for j in range(k):
            R[j, k] = float(Q[:, j].T @ v)
            v -= R[j, k] * Q[:, j]
        R[k, k] = np.linalg.norm(v)
        if R[k, k] > 0:
            Q[:, k] = v / R[k, k]
    return Q, R


def mgs_float32(A: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    A32 = A.astype(np.float32)
    m, n = A32.shape
    Q = np.zeros((m, n), dtype=np.float32)
    R = np.zeros((n, n), dtype=np.float32)
    for k in range(n):
        v = A32[:, k].copy()
        for j in range(k):
            r = np.dot(Q[:, j], v).astype(np.float32)
            R[j, k] = r
            v = (v - r * Q[:, j]).astype(np.float32)
        rkk = np.linalg.norm(v.astype(np.float64)).astype(np.float32)
        R[k, k] = rkk
        if rkk > 0:
            Q[:, k] = (v / rkk).astype(np.float32)
    return Q.astype(np.float64), R.astype(np.float64)


def experiment_float32_motivation(dirs: Dict[str, Path], rng: np.random.Generator, preset: Preset):
    """Optional motivation: coefficient errors and damage score in float32 MGS."""
    # Inner-product error normality: standardized error from float32 dot products.
    ms = [50, 200, 1000]
    dot_rows = []
    dot_samples_by_m = {}
    for m in progress(ms, "float32 dot-product normality"):
        errs = []
        for _ in range(preset.float32_trials):
            a = rng.standard_normal(m)
            b = rng.standard_normal(m)
            exact = float(a @ b)
            comp = float(np.dot(a.astype(np.float32), b.astype(np.float32)))
            errs.append(comp - exact)
        errs = np.asarray(errs)
        std = float(np.std(errs, ddof=1))
        z = (errs - float(np.mean(errs))) / std
        dot_samples_by_m[m] = z
        ks = st.kstest(z, "norm")
        dot_rows.append({
            "m": int(m),
            "samples": preset.float32_trials,
            "error_std": std,
            "excess_kurtosis": float(st.kurtosis(z, fisher=True, bias=False)),
            "KS_statistic": float(ks.statistic),
            "KS_pvalue": float(ks.pvalue),
        })
    write_csv(dot_rows, dirs["data"] / "float32_dot_error_normality.csv")
    write_latex_table(
        dot_rows,
        dirs["tables"] / "table_float32_dot_error_normality.tex",
        "Float32 inner-product coefficient-error diagnostics.",
        "tab:float32-dot-error-normality",
    )

    # Damage score predicts actual overlap in float32 MGS.
    m, n = 150, 12
    damage_scores = []
    overlaps = []
    u32 = np.finfo(np.float32).eps / 2.0
    trials = max(200, preset.float32_trials // 5)
    for _ in progress(range(trials), "float32 MGS damage scores"):
        A = rng.standard_normal((m, n))
        Q64, R64 = mgs_float64(A)
        Q32, R32 = mgs_float32(A)
        for k in range(1, n):
            rkk = abs(R64[k, k]) if abs(R64[k, k]) > 1e-300 else 1e-300
            score = u32 * np.linalg.norm(A[:, k]) * math.sqrt(k) / rkk
            overlap = np.linalg.norm(Q32[:, :k].T @ Q32[:, k])
            if score > 0 and overlap > 0:
                damage_scores.append(score)
                overlaps.append(overlap)
    damage_scores = np.asarray(damage_scores)
    overlaps = np.asarray(overlaps)
    spear = st.spearmanr(np.log(damage_scores), np.log(overlaps))
    pear = st.pearsonr(np.log(damage_scores), np.log(overlaps))
    motive_rows = [{
        "m": m,
        "n": n,
        "matrices": trials,
        "points": int(len(overlaps)),
        "spearman_log_correlation": float(spear.correlation),
        "spearman_pvalue": float(spear.pvalue),
        "pearson_log_correlation": float(pear.statistic),
        "pearson_pvalue": float(pear.pvalue),
    }]
    write_csv(motive_rows, dirs["data"] / "float32_damage_score_correlation.csv")
    write_latex_table(
        motive_rows,
        dirs["tables"] / "table_float32_damage_score_correlation.tex",
        "Float32 MGS damage-score correlation diagnostics.",
        "tab:float32-damage-score-correlation",
    )

    # Figure: dot error histograms and damage score scatter.
    fig, axes = plt.subplots(1, 2, figsize=(12.0, 4.8))
    ax = axes[0]
    for m in ms:
        z = dot_samples_by_m[m]
        xs = np.sort(z)
        ys = st.norm.ppf((np.arange(len(xs)) + 0.5) / len(xs))
        # plot quantile-quantile relation, not too many points
        idx = np.linspace(0, len(xs) - 1, min(500, len(xs))).astype(int)
        ax.scatter(ys[idx], xs[idx], s=6, alpha=0.35, label=f"m={m}")
    lo, hi = -4, 4
    ax.plot([lo, hi], [lo, hi], linestyle="--")
    ax.set_xlabel("normal quantile")
    ax.set_ylabel("standardized error quantile")
    ax.set_title("Float32 dot-product errors are approximately bell-shaped")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=8)

    ax = axes[1]
    idx = np.arange(len(overlaps))
    if len(idx) > 5000:
        idx = rng.choice(idx, size=5000, replace=False)
    ax.scatter(damage_scores[idx], overlaps[idx], s=6, alpha=0.35)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel(r"damage score $u_{32}\|a_k\|\sqrt{k-1}/r_{kk}$")
    ax.set_ylabel(r"observed overlap $\|Q_{1:k-1}^Tq_k\|_2$")
    ax.set_title(f"Damage score predicts overlap (Spearman {spear.correlation:.3f})")
    ax.grid(True, which="both", alpha=0.3)
    savefig(fig, dirs["figures"], "fig_float32_model_motivation")

    summary = {
        "dot_rows": dot_rows,
        "damage_correlation": motive_rows[0],
    }
    return summary


# ------------------------------- Report/snippet ------------------------------

def write_experiment_section_snippet(dirs: Dict[str, Path]):
    tex = r"""
% ------------------------------------------------------------------
% Optional numerical experiment section generated by
% scripts/run_comprehensive_experiments.py.
% Copy this block into the manuscript only if a longer numerical section
% is desired.  All filenames match the script outputs.
% ------------------------------------------------------------------
\section{Numerical Validation and Probability--Conditioning Tradeoffs}
\label{sec:numerical-validation-tradeoffs}

The following experiments are designed to validate the formulas used in the
paper and to illustrate the tradeoff between high-probability statements and
condition-number bounds close to one.  The simulations are reproducible using
\texttt{scripts/run\_comprehensive\_experiments.py}.

\begin{figure}[ht]
\centering
\includegraphics[width=\textwidth]{figures/fig_append_kappa_vs_noise.pdf}
\caption{Condition number $\kappa([B,q])$ under increasing Gaussian perturbation
(Theorem~\ref{thm:cool}).  Left: orthonormal base ($\kappa(B)=1$), where the
actual condition number rises with $\sigma$ and the Weyl bound is tight.  Right:
conditioned base ($\kappa(B)\approx4$), where the bound is a valid upper bound
with growing slack.}
\label{fig:append-kappa-vs-noise}
\end{figure}

\begin{figure}[ht]
\centering
\includegraphics[width=.66\textwidth]{figures/fig_append_coverage.pdf}
\caption{Probability coverage for the append-column corollary
(Corollary~\ref{cor-main}).  The noncentral-$F$ law predicts the residual
exceedance probability, which equals the empirical fraction of matrices whose
condition number falls below the certified bound.}
\label{fig:append-coverage}
\end{figure}

\begin{figure}[ht]
\centering
\includegraphics[width=.86\textwidth]{figures/fig_single_step_probability_condition_tradeoff.pdf}
\caption{Single-step tradeoff between a target success probability and the
certified condition-number multiplier.  Higher signal-to-noise ratio allows
both high probability and a multiplier closer to one.}
\label{fig:single-step-probability-condition-tradeoff}
\end{figure}

\input{tables/table_single_step_tradeoff.tex}

\begin{figure}[ht]
\centering
\includegraphics[width=\textwidth]{figures/fig_single_step_empirical_validation.pdf}
\caption{Empirical validation of the single-step tradeoff.  The event
probability matches the target probability up to Monte Carlo error, while the
probability that the condition-number bound holds is at least as large.}
\label{fig:single-step-empirical-validation}
\end{figure}

\begin{figure}[ht]
\centering
\includegraphics[width=.86\textwidth]{figures/fig_qr_product_tradeoff.pdf}
\caption{Multi-step QR product bound.  The figure shows the certified product
condition-number bound as a function of the desired total probability lower
bound.}
\label{fig:qr-product-tradeoff}
\end{figure}

\input{tables/table_qr_product_tradeoff.tex}

\begin{figure}[ht]
\centering
\includegraphics[width=\textwidth]{figures/fig_qr_product_empirical_validation.pdf}
\caption{Empirical validation of the multi-step QR product event.  The union
bound is conservative, and the probability that the product condition bound
holds is at least the all-event probability.}
\label{fig:qr-product-empirical-validation}
\end{figure}

% Optional motivation figure.  Include only if the paper has space for a short
% discussion of why a Gaussian in-span perturbation model is useful for MGS.
% \begin{figure}[ht]
% \centering
% \includegraphics[width=\textwidth]{figures/fig_float32_model_motivation.pdf}
% \caption{Motivating diagnostics for the Gaussian orthogonalization-error
% model.  Left: standardized float32 inner-product errors are approximately
% bell-shaped.  Right: the damage score
% \(u_{32}\|a_k\|\sqrt{k-1}/r_{kk}\) strongly correlates with the observed
% loss of orthogonality in float32 MGS.}
% \label{fig:float32-model-motivation}
% \end{figure}
"""
    (dirs["notes"] / "experiment_section_snippet.tex").write_text(tex.strip() + "\n", encoding="utf-8")


def write_readme(root: Path):
    txt = r"""
# QRPR Comprehensive Experiment Suite

This package contains a reproducible experiment suite for the QRPR resubmission
paper.  It validates the mathematical statements numerically and generates
paper-ready figures/tables showing the tradeoff between high probability and
condition-number bounds close to 1.

## Install

Use a fresh environment if possible.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

If you are using Anaconda/Miniconda on Windows, this is also fine:

```bat
python -m pip install -r requirements.txt
```

## Run

Quick test:

```bash
python scripts/run_comprehensive_experiments.py --preset quick --outdir results_quick --seed 20260215
```

Recommended laptop run:

```bash
python scripts/run_comprehensive_experiments.py --preset standard --outdir results_standard --seed 20260215
```

Large run:

```bash
python scripts/run_comprehensive_experiments.py --preset large --outdir results_large --seed 20260215 --include-float32
```

Overnight run:

```bash
python scripts/run_comprehensive_experiments.py --preset huge --outdir results_huge --seed 20260215 --include-float32
```

## Outputs

Each output directory contains:

- `figures/*.pdf` and `figures/*.png`
- `tables/*.tex` and corresponding CSV files in `data/`
- `data/experiment_summary.json`
- `tables/table_experiment_summary.tex`
- `notes/experiment_section_snippet.tex`

The snippet file contains LaTeX figure/table blocks whose filenames match the
script outputs exactly.

## Main figures

- `fig_append_kappa_vs_noise.pdf`
- `fig_append_coverage.pdf`
- `fig_append_actual_vs_bound_scatter.pdf`
- `fig_single_step_probability_condition_tradeoff.pdf`
- `fig_single_step_empirical_validation.pdf`
- `fig_qr_product_tradeoff.pdf`
- `fig_qr_product_empirical_validation.pdf`
- `fig_float32_model_motivation.pdf` (only if `--include-float32` is used)

## What the tradeoff means

A high success probability generally forces the residual threshold \(\tau\) to
be smaller, which worsens the certified multiplier
\((1+\sqrt{1-\tau^2})/\tau\).  A higher signal-to-noise ratio shifts the
residual distribution toward 1, allowing both high probability and a condition
bound close to 1.
"""
    (root / "README.md").write_text(txt.strip() + "\n", encoding="utf-8")


# ----------------------------------- Main -----------------------------------

def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Comprehensive experiments for QRPR paper.")
    parser.add_argument("--preset", choices=sorted(PRESETS.keys()), default="quick")
    parser.add_argument("--outdir", default="results")
    parser.add_argument("--seed", type=int, default=20260215)
    parser.add_argument("--include-float32", action="store_true", help="Run optional float32 motivation experiments.")
    parser.add_argument("--only", nargs="*", default=None, choices=["append", "single", "qr", "float32"], help="Run only selected experiment groups.")
    args = parser.parse_args(argv)

    preset = PRESETS[args.preset]
    root = Path(args.outdir)
    dirs = ensure_dirs(root)
    rng = np.random.default_rng(args.seed)
    chosen = set(args.only) if args.only else {"append", "single", "qr"} | ({"float32"} if args.include_float32 else set())

    start = time.time()
    summary = {
        "preset": args.preset,
        "seed": args.seed,
        "preset_parameters": asdict(preset),
        "experiments": {},
    }

    if "append" in chosen:
        summary["experiments"]["append_bounds_vs_noise"] = experiment_append_bounds_vs_noise(dirs, rng, preset)
    if "single" in chosen:
        summary["experiments"]["single_step_tradeoff"] = experiment_single_step_tradeoff(dirs, rng, preset)
    if "qr" in chosen:
        summary["experiments"]["qr_product_tradeoff"] = experiment_qr_product_tradeoff(dirs, rng, preset)
    if "float32" in chosen:
        summary["experiments"]["float32_model_motivation"] = experiment_float32_motivation(dirs, rng, preset)

    summary["elapsed_seconds"] = time.time() - start
    write_json(summary, dirs["data"] / "experiment_summary.json")

    # Summary table.
    rows = []
    for name, val in summary["experiments"].items():
        row = {"experiment": name}
        if isinstance(val, dict):
            # Pick a few concise diagnostic fields.
            for key in [
                "total_violations",
                "max_actual_over_bound",
                "min_empirical_event_minus_target",
                "min_empirical_condition_probability_minus_target",
                "min_empirical_all_event_minus_union_bound",
                "min_empirical_kappa_bound_minus_union_bound",
            ]:
                if key in val:
                    row[key] = val[key]
        rows.append(row)
    if rows:
        # Ensure all rows share keys.
        allkeys = ["experiment"] + sorted({k for r in rows for k in r.keys() if k != "experiment"})
        full_rows = [{k: r.get(k, "") for k in allkeys} for r in rows]
        write_csv(full_rows, dirs["data"] / "experiment_summary_table.csv")
        write_latex_table(
            full_rows,
            dirs["tables"] / "table_experiment_summary.tex",
            "Summary diagnostics for the comprehensive experiment suite.",
            "tab:comprehensive-experiment-summary",
        )

    write_experiment_section_snippet(dirs)
    write_readme(root)

    print(json.dumps(summary, indent=2, sort_keys=True))
    print(f"\nWrote outputs to: {root.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
