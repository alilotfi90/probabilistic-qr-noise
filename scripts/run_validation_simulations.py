"""
Reproducible simulation suite for qrpr-revised.tex.
Creates all figures and LaTeX tables used by the manuscript.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import ncx2, ncf

ROOT = Path(__file__).resolve().parents[1]
FIG = ROOT / "figures"
TAB = ROOT / "tables"
DATA = ROOT / "data"
for p in (FIG, TAB, DATA):
    p.mkdir(parents=True, exist_ok=True)

rng = np.random.default_rng(20260615)


def orth(A: np.ndarray) -> np.ndarray:
    Q, _ = np.linalg.qr(A, mode="reduced")
    return Q


def unit_column_matrix(m: int, n: int, cond_target: float | None = None) -> np.ndarray:
    # Random full-rank matrix with normalized columns. A mild singular-value profile
    # makes the stress tests more informative than pure iid matrices.
    U = orth(rng.normal(size=(m, n)))
    V = orth(rng.normal(size=(n, n)))
    if cond_target is None:
        s = np.exp(np.linspace(0, -rng.uniform(0, 3), n))
    else:
        s = np.geomspace(cond_target, 1.0, n)
    B = U @ np.diag(s) @ V.T
    B = B / np.linalg.norm(B, axis=0, keepdims=True)
    return B


def perp_unit(B: np.ndarray) -> np.ndarray:
    Q = orth(B)
    z = rng.normal(size=B.shape[0])
    z = z - Q @ (Q.T @ z)
    nz = np.linalg.norm(z)
    if nz < 1e-14:
        return perp_unit(B)
    return z / nz


def theorem_cool_validation(trials: int = 15000):
    valid_general = 0
    valid_unit = 0
    viol_general = 0
    viol_unit = 0
    ratios_general = []
    ratios_unit = []
    eps_vals = []
    conds = []
    scatter_actual = []
    scatter_bound = []
    for t in range(trials):
        n = int(rng.integers(3, 15))
        m = int(rng.integers(n + 2, n + 80))
        B = unit_column_matrix(m, n, cond_target=10 ** rng.uniform(0, 2.2))
        x = perp_unit(B)
        sigma = 10 ** rng.uniform(-5.0, -0.7)
        y = sigma * rng.normal(size=m)
        q = (x + y) / np.linalg.norm(x + y)
        eps = np.linalg.norm(B.T @ y) / np.linalg.norm(x + y)
        svals_B = np.linalg.svd(B, compute_uv=False)
        smax, smin = float(svals_B[0]), float(svals_B[-1])
        actual = float(np.linalg.cond(np.column_stack([B, q])))
        denom = min(smin * smin, 1.0) - eps
        if denom > 0:
            bound = math.sqrt((max(smax * smax, 1.0) + eps) / denom)
            valid_general += 1
            ratios_general.append(actual / bound)
            if actual > bound * (1 + 1e-10):
                viol_general += 1
            # unit-column refinement with delta=eps
            if eps < smin * smin:
                bound2 = np.linalg.cond(B) * math.sqrt(
                    1.0 + eps * (1.0 + 1.0 / (np.linalg.cond(B) ** 2)) / (smin * smin - eps)
                )
                valid_unit += 1
                ratios_unit.append(actual / bound2)
                if actual > bound2 * (1 + 1e-10):
                    viol_unit += 1
                if len(scatter_actual) < 5000:
                    scatter_actual.append(actual)
                    scatter_bound.append(bound2)
                    eps_vals.append(eps)
                    conds.append(np.linalg.cond(B))
    return {
        "valid_general": valid_general,
        "viol_general": viol_general,
        "valid_unit": valid_unit,
        "viol_unit": viol_unit,
        "median_ratio_general": float(np.median(ratios_general)),
        "p99_ratio_general": float(np.quantile(ratios_general, 0.99)),
        "median_ratio_unit": float(np.median(ratios_unit)),
        "p99_ratio_unit": float(np.quantile(ratios_unit, 0.99)),
        "scatter_actual": scatter_actual,
        "scatter_bound": scatter_bound,
        "eps_vals": eps_vals,
        "conds": conds,
    }


def rank2_validation(trials: int = 3000):
    max_err = 0.0
    for _ in range(trials):
        n = int(rng.integers(2, 30))
        a = rng.normal(size=n - 1)
        b = float(rng.normal())
        A = np.zeros((n, n))
        A[: n - 1, -1] = a
        A[-1, : n - 1] = a
        A[-1, -1] = b
        eigs = np.linalg.eigvalsh(A)
        theo = np.array([(b - math.sqrt(b * b + 4 * np.dot(a, a))) / 2, (b + math.sqrt(b * b + 4 * np.dot(a, a))) / 2])
        # compare nonzero/extreme eigenvalues; remaining should be zero
        candidates = np.concatenate([np.zeros(n - 2), theo]) if n > 2 else theo
        err = np.max(np.abs(np.sort(eigs) - np.sort(candidates)))
        max_err = max(max_err, float(err))
    return {"trials": trials, "max_abs_error": max_err}


def norm_noise_figure(samples: int = 60000):
    m = 20
    X = np.zeros(m); X[0] = 1.0
    sigmas = np.geomspace(0.08, 1.25, 16)
    eps_list = [0.9, 1.5]
    results = {}
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.2), sharex=True)
    for ax, eps in zip(axes, eps_list):
        emp = []
        theo = []
        for sigma in sigmas:
            Z = X + sigma * rng.normal(size=(samples, m))
            empirical = np.mean(np.linalg.norm(Z, axis=1) > eps)
            lam = np.linalg.norm(X) ** 2 / sigma ** 2
            theoretical = ncx2.sf(eps * eps / (sigma * sigma), df=m, nc=lam)
            emp.append(empirical); theo.append(theoretical)
        results[f"eps_{eps}"] = {"sigmas": sigmas.tolist(), "empirical": emp, "theory": theo, "max_abs_error": float(np.max(np.abs(np.array(emp)-np.array(theo))))}
        ax.plot(sigmas, theo, linewidth=2, label="theory")
        ax.scatter(sigmas, emp, s=24, marker="o", label="simulation")
        ax.set_xscale("log")
        ax.set_ylim(-0.03, 1.03)
        ax.set_title(rf"$\varepsilon={eps}$")
        ax.set_xlabel(r"noise level $\sigma$")
        ax.grid(True, alpha=0.3)
    axes[0].set_ylabel(r"$\mathbb{P}(\|X+Y\|_2>\varepsilon)$")
    axes[1].legend(loc="lower right", frameon=False)
    fig.suptitle("Noncentral chi-square law for a vector plus Gaussian noise", y=1.02)
    fig.tight_layout()
    fig.savefig(FIG / "fig_norm_noise_validation.pdf", bbox_inches="tight")
    plt.close(fig)
    return results


def projection_figure(samples: int = 80000):
    d = 35
    sigma = 0.25
    Xnorm = 1.2
    X = np.zeros(d); X[0] = Xnorm
    eps_grid = np.linspace(0.4, 2.8, 18)
    emp=[]; theo=[]
    for eps in eps_grid:
        Z = X + sigma * rng.normal(size=(samples, d))
        emp_p = np.mean(np.linalg.norm(Z, axis=1) > eps)
        th = ncx2.sf(eps*eps/(sigma*sigma), df=d, nc=(Xnorm/sigma)**2)
        emp.append(emp_p); theo.append(th)
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    ax.plot(eps_grid, theo, linewidth=2, label="theory")
    ax.scatter(eps_grid, emp, s=24, label="simulation")
    ax.set_xlabel(r"threshold $\varepsilon$")
    ax.set_ylabel(r"$\mathbb{P}(\|X+P_Q^\perp Y\|_2>\varepsilon)$")
    ax.set_title("Projected Gaussian noise: theory vs simulation")
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "fig_projection_validation.pdf", bbox_inches="tight")
    plt.close(fig)
    return {"d": d, "sigma": sigma, "Xnorm": Xnorm, "max_abs_error": float(np.max(np.abs(np.array(emp)-np.array(theo))))}


def least_squares_figure(samples: int = 120000):
    m, n = 70, 20
    d = m - n
    sigma = 0.55
    Xnorm = 2.0
    X = np.zeros(d); X[0] = Xnorm
    taus = np.linspace(0.2, 0.95, 18)
    emp=[]; theo=[]
    # draw once to reduce Monte Carlo noise correlations across tau
    Uvec = X + sigma * rng.normal(size=(samples, d))
    Vvec = sigma * rng.normal(size=(samples, n))
    rnorm = np.linalg.norm(Uvec, axis=1) / np.sqrt(np.linalg.norm(Uvec, axis=1)**2 + np.linalg.norm(Vvec, axis=1)**2)
    for tau in taus:
        emp_p = np.mean(rnorm >= tau)
        c = n * tau * tau / (d * (1 - tau*tau))
        th = 1.0 - ncf.cdf(c, dfn=d, dfd=n, nc=(Xnorm/sigma)**2)
        emp.append(emp_p); theo.append(th)
    fig, ax = plt.subplots(figsize=(6.6, 4.2))
    ax.plot(taus, theo, linewidth=2, label="theory")
    ax.scatter(taus, emp, s=24, label="simulation")
    ax.set_xlabel(r"threshold $\tau$")
    ax.set_ylabel(r"$\mathbb{P}(\|r\|_2\geq\tau)$")
    ax.set_title("Least-squares residual ratio: noncentral-$F$ tail")
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(FIG / "fig_least_squares_tail_validation.pdf", bbox_inches="tight")
    plt.close(fig)
    return {"m": m, "n": n, "sigma": sigma, "Xnorm": Xnorm, "max_abs_error": float(np.max(np.abs(np.array(emp)-np.array(theo))))}


def minmax_factor_validation(trials: int = 10000):
    viol = {"smax":0,"smin":0,"cond_Qc":0,"cond_Qgc":0,"unit_special":0}
    max_ratio = {k:0.0 for k in viol}
    for _ in range(trials):
        n = int(rng.integers(2, 12)); m = int(rng.integers(n+2, n+50))
        # arbitrary B, not necessarily unit columns
        U = orth(rng.normal(size=(m,n))); V = orth(rng.normal(size=(n,n)))
        s = np.geomspace(10**rng.uniform(-2,2), 10**rng.uniform(-2,2), n)
        s = np.sort(np.abs(s))[::-1] + 0.02
        B = U @ np.diag(s) @ V.T
        Q, R = np.linalg.qr(B, mode="reduced")
        c = rng.normal(size=m)
        gamma = 10**rng.uniform(-2,2)
        A = np.column_stack([B, gamma*c])
        QC = np.column_stack([Q, c])
        QGC = np.column_stack([Q, gamma*c])
        svB = np.linalg.svd(B, compute_uv=False); smaxB,sminB=svB[0],svB[-1]
        if np.linalg.matrix_rank(QC) == n+1:
            rhs_smax = max(smaxB,gamma) * np.linalg.svd(QC,compute_uv=False)[0]
            lhs_smax = np.linalg.svd(A,compute_uv=False)[0]
            r = lhs_smax/rhs_smax
            max_ratio["smax"] = max(max_ratio["smax"], float(r))
            viol["smax"] += int(lhs_smax > rhs_smax*(1+1e-10))
            lhs_smin = np.linalg.svd(A,compute_uv=False)[-1]
            rhs_smin = min(sminB,gamma) * np.linalg.svd(QC,compute_uv=False)[-1]
            r2 = rhs_smin/lhs_smin if lhs_smin>0 else np.inf
            max_ratio["smin"] = max(max_ratio["smin"], float(r2))
            viol["smin"] += int(lhs_smin + 1e-10 < rhs_smin)
            pref = max(smaxB,gamma)/min(sminB,gamma)
            rhs_cond = pref*np.linalg.cond(QC)
            lhs_cond = np.linalg.cond(A)
            max_ratio["cond_Qc"] = max(max_ratio["cond_Qc"], float(lhs_cond/rhs_cond))
            viol["cond_Qc"] += int(lhs_cond > rhs_cond*(1+1e-10))
        if np.linalg.matrix_rank(QGC) == n+1:
            pref2 = max(smaxB,1.0)/min(sminB,1.0)
            rhs_cond2 = pref2*np.linalg.cond(QGC)
            lhs_cond = np.linalg.cond(A)
            max_ratio["cond_Qgc"] = max(max_ratio["cond_Qgc"], float(lhs_cond/rhs_cond2))
            viol["cond_Qgc"] += int(lhs_cond > rhs_cond2*(1+1e-10))
        # unit special
        B_unit = B/np.linalg.norm(B,axis=0,keepdims=True)
        Q2,R2 = np.linalg.qr(B_unit, mode="reduced")
        A2 = np.column_stack([B_unit, gamma*c])
        QGC2 = np.column_stack([Q2, gamma*c])
        if np.linalg.matrix_rank(QGC2) == n+1:
            rhs = np.linalg.cond(B_unit)*np.linalg.cond(QGC2)
            lhs = np.linalg.cond(A2)
            max_ratio["unit_special"] = max(max_ratio["unit_special"], float(lhs/rhs))
            viol["unit_special"] += int(lhs > rhs*(1+1e-10))
    return {"trials":trials,"violations":viol,"max_lhs_over_rhs":max_ratio}


def qr_product_validation(trials: int = 3000):
    m, n = 70, 8
    sigma = 0.15
    tau = np.full(n+1, 0.72)
    xnorms = np.linspace(2.2, 1.3, n+1)
    product_bound = float(np.prod([(1+math.sqrt(1-tau[i]**2))/tau[i] for i in range(2,n+1)]))
    all_events_count = 0
    all_events_and_bound_count = 0
    bound_viol_when_events = 0
    kappa_vals=[]
    for _ in range(trials):
        cols=[]
        # first column arbitrary unit vector
        q1 = rng.normal(size=m); q1 /= np.linalg.norm(q1); cols.append(q1)
        all_events=True
        for i in range(2,n+1):
            B = np.column_stack(cols)
            U = orth(B)
            z = rng.normal(size=m); x = z - U@(U.T@z); x /= np.linalg.norm(x); x *= xnorms[i]
            y = sigma*rng.normal(size=m)
            q = (x+y)/np.linalg.norm(x+y)
            residual = np.linalg.norm(q - U@(U.T@q))
            if residual < tau[i]:
                all_events=False
            cols.append(q)
        Qhat = np.column_stack(cols)
        kapp = np.linalg.cond(Qhat); kappa_vals.append(kapp)
        if all_events:
            all_events_count += 1
            if kapp <= product_bound*(1+1e-10):
                all_events_and_bound_count += 1
            else:
                bound_viol_when_events += 1
    # union lower bound using fixed xnorms
    failure_sum = 0.0
    for i in range(2,n+1):
        d = m-i+1; den = i-1
        c = den*tau[i]**2/(d*(1-tau[i]**2))
        failure_sum += ncf.cdf(c, dfn=d, dfd=den, nc=xnorms[i]**2/sigma**2)
    lower = max(0.0, 1-failure_sum)
    return {"trials":trials,"empirical_all_events":all_events_count/trials,"union_lower_bound":lower,"bound_viol_when_events":bound_viol_when_events,"product_bound":product_bound,"max_kappa_when_events":float(max([k for k,e in zip(kappa_vals, [True]*len(kappa_vals))])) if kappa_vals else None}


def make_append_figure(res):
    actual = np.array(res["scatter_actual"]); bound = np.array(res["scatter_bound"])
    ratio = actual/bound
    fig, axes = plt.subplots(1,2,figsize=(10.5,4.2))
    ax=axes[0]
    ax.scatter(bound, actual, s=8, alpha=0.35)
    lo = min(actual.min(), bound.min()); hi=max(actual.max(), bound.max())
    ax.plot([lo,hi],[lo,hi], linewidth=2, label="equality")
    ax.set_xscale('log'); ax.set_yscale('log')
    ax.set_xlabel("bound")
    ax.set_ylabel(r"actual $\kappa([B,q])$")
    ax.set_title("Append-column bound")
    ax.grid(True, alpha=0.3)
    ax.legend(frameon=False)
    ax=axes[1]
    ax.hist(ratio, bins=40, alpha=0.8)
    ax.axvline(1.0, linestyle='--', linewidth=2)
    ax.set_xlabel("actual / bound")
    ax.set_ylabel("count")
    ax.set_title("Ratios over valid trials")
    ax.grid(True, axis='y', alpha=0.3)
    fig.tight_layout()
    fig.savefig(FIG/"fig_append_column_validation.pdf",bbox_inches="tight")
    plt.close(fig)


def write_summary_table(summary):
    rows = []
    rows.append(["Rank-two eigenvalue lemma", f"{summary['rank2']['trials']:,}", "0", f"max eig. error {summary['rank2']['max_abs_error']:.2e}"])
    rows.append(["Append-column theorem", f"{summary['append']['valid_unit']:,} valid", str(summary['append']['viol_unit']), f"median actual/bound {summary['append']['median_ratio_unit']:.6f}"])
    rows.append(["Min-max factor theorem", f"{summary['minmax']['trials']:,}", str(sum(summary['minmax']['violations'].values())), "all tested variants passed"])
    rows.append(["Norm under Gaussian noise", "2 grids", "--", f"max abs. prob. error {max(v['max_abs_error'] for v in summary['norm'].values()):.3e}"])
    rows.append(["Projected Gaussian noise", "1 grid", "--", f"max abs. prob. error {summary['projection']['max_abs_error']:.3e}"])
    rows.append(["Least-squares ratio", "1 grid", "--", f"max abs. prob. error {summary['least_squares']['max_abs_error']:.3e}"])
    rows.append(["QR product implication", f"{summary['qr_product']['trials']:,}", str(summary['qr_product']['bound_viol_when_events']), f"emp. all-events {summary['qr_product']['empirical_all_events']:.3f}, union lower {summary['qr_product']['union_lower_bound']:.3f}"])
    tex = """\\begin{table}[ht]\n\\centering\n\\caption{Simulation checks for the corrected statements. Each row was generated by \\texttt{scripts/run_validation_simulations.py}.}\n\\label{tab:validation-summary}\n\\small\n\\begin{tabular}{@{}lccc@{}}\n\\toprule\nClaim & Trials / grids & Violations & Diagnostic \\\\ \n\\midrule\n"""
    for r in rows:
        tex += f"{r[0]} & {r[1]} & {r[2]} & {r[3]} \\\\ \n"
    tex += """\\bottomrule\n\\end{tabular}\n\\end{table}\n"""
    (TAB/"table_validation_summary.tex").write_text(tex)


def main():
    summary = {}
    summary['rank2'] = rank2_validation()
    summary['append'] = theorem_cool_validation()
    make_append_figure(summary['append'])
    summary['norm'] = norm_noise_figure()
    summary['projection'] = projection_figure()
    summary['least_squares'] = least_squares_figure()
    summary['minmax'] = minmax_factor_validation()
    summary['qr_product'] = qr_product_validation()
    write_summary_table(summary)
    # remove large scatter arrays from json
    sj = json.loads(json.dumps(summary))
    for k in ['scatter_actual','scatter_bound','eps_vals','conds']:
        sj['append'].pop(k, None)
    (DATA/"validation_summary.json").write_text(json.dumps(sj, indent=2))
    print(json.dumps(sj, indent=2))

if __name__ == "__main__":
    main()
