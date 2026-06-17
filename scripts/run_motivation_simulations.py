from __future__ import annotations
import json, math, argparse
from pathlib import Path
import numpy as np
from scipy import stats
import matplotlib.pyplot as plt

U32 = 2.0 ** -24


def ensure_dirs(outdir: Path):
    for name in ["figures", "tables", "data", "notes"]:
        (outdir/name).mkdir(parents=True, exist_ok=True)


def matrix_with_condition(m, n, kappa, rng, unit_columns=True):
    U, _ = np.linalg.qr(rng.standard_normal((m, n)))
    V, _ = np.linalg.qr(rng.standard_normal((n, n)))
    s = np.geomspace(1.0, 1.0 / kappa, n)
    A = U @ np.diag(s) @ V.T
    if unit_columns:
        A = A / np.linalg.norm(A, axis=0, keepdims=True)
    return A


def mgs(A, dtype=np.float64):
    A = np.asarray(A, dtype=dtype)
    m, n = A.shape
    Q = np.zeros((m, n), dtype=dtype)
    R = np.zeros((n, n), dtype=dtype)
    for k in range(n):
        v = A[:, k].copy()
        for j in range(k):
            R[j, k] = Q[:, j] @ v
            v = v - R[j, k] * Q[:, j]
        R[k, k] = np.sqrt(v @ v)
        Q[:, k] = v / R[k, k]
    return Q, R


def noisy_mgs_on_matrix(A, sigma_cols, rng):
    m, n = A.shape
    Q = np.zeros((m, n))
    xnorms = np.zeros(n)
    Q[:, 0] = A[:, 0] / np.linalg.norm(A[:, 0])
    xnorms[0] = np.linalg.norm(A[:, 0])
    for k in range(1, n):
        U, _ = np.linalg.qr(Q[:, :k])
        x = A[:, k] - U @ (U.T @ A[:, k])
        xnorms[k] = np.linalg.norm(x)
        y = U @ (sigma_cols[k] * rng.standard_normal(k))
        v = x + y
        Q[:, k] = v / np.linalg.norm(v)
    return Q, xnorms


def exact_mgs_residual_norms(A):
    _, R = mgs(A, dtype=np.float64)
    return np.abs(np.diag(R))


def orth_loss(Q):
    return np.linalg.cond(Q.astype(np.float64)) - 1.0


def overlap_by_column(Q):
    n = Q.shape[1]
    return np.array([float(np.linalg.norm(Q[:, :k].T @ Q[:, k])) for k in range(1, n)])


def inner_product_error_clt(rng, trials=4000, ms=(50, 200, 1000)):
    rows = []
    data = {}
    for m in ms:
        deltas = np.empty(trials)
        for t in range(trials):
            a1 = rng.standard_normal(m)
            a2 = rng.standard_normal(m)
            q1 = a1 / np.linalg.norm(a1)
            exact = float(q1 @ a2)
            fl = float(np.asarray(q1, dtype=np.float32) @ np.asarray(a2, dtype=np.float32))
            deltas[t] = fl - exact
        std = float(deltas.std(ddof=1))
        z = (deltas - float(deltas.mean())) / std
        rows.append({
            "m": m, "samples": trials, "std_delta": std,
            "KS_to_normal": float(stats.kstest(z, 'norm').statistic),
            "skewness": float(stats.skew(z, bias=False)),
            "excess_kurtosis": float(stats.kurtosis(z, fisher=True, bias=False)),
        })
        data[m] = z
    return rows, data


def paired_samples(m, n, kappa_A, c, T, rng):
    f32 = np.zeros(T); mod = np.zeros(T)
    pred_scores = []; obs_overlaps = []
    for t in range(T):
        A = matrix_with_condition(m, n, kappa_A, rng, unit_columns=True)
        Q32, _ = mgs(A, dtype=np.float32)
        f32[t] = orth_loss(Q32)
        sig_cols = c * U32 * np.linalg.norm(A, axis=0)
        Qm, _ = noisy_mgs_on_matrix(A, sig_cols, rng)
        mod[t] = orth_loss(Qm)
        rdiag = exact_mgs_residual_norms(A)
        s = overlap_by_column(Q32.astype(np.float64))
        for k in range(1, n):
            score = U32 * np.linalg.norm(A[:, k]) * math.sqrt(k) / max(rdiag[k], 1e-300)
            if s[k-1] > 0 and np.isfinite(score) and np.isfinite(s[k-1]):
                pred_scores.append(score); obs_overlaps.append(s[k-1])
    return f32, mod, np.array(pred_scores), np.array(obs_overlaps)


def fit_c(train_config, rng, Tfit=120):
    m, n, kappa_A = train_config
    cs = np.geomspace(0.05, 5.0, 21)
    gaps = []
    for c in cs:
        local = np.random.default_rng(int(rng.integers(0, 2**32-1)))
        f, g, _, _ = paired_samples(m, n, kappa_A, c, Tfit, local)
        gaps.append(abs(np.log(np.median(np.maximum(g, 1e-20))) - np.log(np.median(np.maximum(f, 1e-20)))))
    return float(cs[int(np.argmin(gaps))])


def make_clt_figure(data, rows, outdir):
    fig, axs = plt.subplots(1, len(rows), figsize=(4*len(rows), 3.6))
    xs = np.linspace(-4, 4, 300)
    for ax, row in zip(np.ravel(axs), rows):
        m = row["m"]; z = data[m]
        ax.hist(z, bins=50, density=True, alpha=0.55, label="standardized errors")
        ax.plot(xs, stats.norm.pdf(xs), 'k-', lw=1.5, label="N(0,1)")
        ax.set_title(f"dot length m={m}\nKS={row['KS_to_normal']:.3f}, kurt={row['excess_kurtosis']:.2f}")
        ax.set_xlim(-4, 4); ax.set_xlabel("standardized coefficient error")
    axs[0].set_ylabel("density"); axs[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(outdir/"figures"/"fig_float32_inner_product_error_normality.pdf", bbox_inches="tight")
    fig.savefig(outdir/"figures"/"fig_float32_inner_product_error_normality.png", dpi=200, bbox_inches="tight")


def kappa_validation(rng, outdir, Tfit=120, Teval=400):
    train = (80, 10, 100.0)
    c = fit_c(train, rng, Tfit=Tfit)
    configs = [(50, 8, 50.0), (80, 10, 100.0), (120, 12, 100.0), (120, 15, 500.0)]
    rows = []; all_scores=[]; all_obs=[]
    fig, ax = plt.subplots(2, len(configs), figsize=(3.55*len(configs), 6.0))
    for i, (m,n,kappa_A) in enumerate(configs):
        f, g, score, obs = paired_samples(m,n,kappa_A,c,Teval,rng)
        pct = np.array([5,10,25,50,75,90,95]); qf = np.percentile(f,pct); qg=np.percentile(g,pct)
        ratios = qg / np.maximum(qf, 1e-30)
        rows.append({"m":m,"n":n,"kappa_A":kappa_A,"trials":Teval,"c_fit":c,
                     "median_float32":float(qf[3]),"median_model":float(qg[3]),
                     "p95_float32":float(qf[-1]),"p95_model":float(qg[-1]),
                     "median_ratio_model_over_float32":float(ratios[3]),
                     "p95_ratio_model_over_float32":float(ratios[-1])})
        all_scores.append(score); all_obs.append(obs)
        lo = max(min(f.min(),g.min())*0.7, 1e-15); hi = max(f.max(),g.max())*1.4
        bins=np.geomspace(lo,hi,32)
        ax[0,i].hist(f,bins=bins,alpha=0.55,label="float32 MGS")
        ax[0,i].hist(g,bins=bins,alpha=0.55,label="Gaussian model")
        ax[0,i].set_xscale('log'); ax[0,i].set_title(f"m={m}, n={n}, kappa={kappa_A:g}")
        if i==0: ax[0,i].set_ylabel("count"); ax[0,i].legend(fontsize=8)
        ax[1,i].loglog(qf,qg,'o',ms=4)
        lim=[max(min(qf.min(),qg.min())*0.75,1e-16), max(qf.max(),qg.max())*1.3]
        ax[1,i].plot(lim,lim,'k-',lw=1)
        ax[1,i].set_xlabel("float32 percentile of kappa(Q)-1")
        if i==0: ax[1,i].set_ylabel("model percentile")
    fig.suptitle(f"Span-confined Gaussian model calibrated once (c={c:.3g})", y=1.02)
    fig.tight_layout()
    fig.savefig(outdir/"figures"/"fig_model_vs_float32_kappa.pdf", bbox_inches="tight")
    fig.savefig(outdir/"figures"/"fig_model_vs_float32_kappa.png", dpi=200, bbox_inches="tight")
    return c, rows, np.concatenate(all_scores), np.concatenate(all_obs)


def damage_score_analysis(scores, obs, outdir):
    mask=(scores>0)&(obs>0)&np.isfinite(scores)&np.isfinite(obs)
    x=np.log10(scores[mask]); y=np.log10(obs[mask])
    pearson=float(np.corrcoef(x,y)[0,1]); spearman=float(stats.spearmanr(x,y).correlation)
    qs=np.quantile(x,np.linspace(0,1,11)); bx=[]; med=[]; q25=[]; q75=[]
    for a,b in zip(qs[:-1],qs[1:]):
        mm=(x>=a)&(x<=b)
        if mm.sum()>5:
            bx.append(float(np.median(x[mm]))); med.append(float(np.median(y[mm])))
            q25.append(float(np.percentile(y[mm],25))); q75.append(float(np.percentile(y[mm],75)))
    fig, ax=plt.subplots(figsize=(6.2,4.6))
    idx=np.random.default_rng(123).choice(len(x), size=min(len(x),3000), replace=False)
    ax.scatter(x[idx],y[idx],s=5,alpha=0.18,label="columns")
    ax.plot(bx,med,'o-',lw=2,label="binned median"); ax.fill_between(bx,q25,q75,alpha=0.2,label="25--75% band")
    ax.set_xlabel("log10(u32 ||a_k|| sqrt(k-1) / r_kk)")
    ax.set_ylabel("log10(||Q_{1:k-1}^T q_k||_2) in float32")
    ax.set_title(f"Damage score predicts column overlap: Spearman={spearman:.2f}")
    ax.legend(fontsize=8); fig.tight_layout()
    fig.savefig(outdir/"figures"/"fig_damage_score_predicts_overlap.pdf", bbox_inches="tight")
    fig.savefig(outdir/"figures"/"fig_damage_score_predicts_overlap.png", dpi=200, bbox_inches="tight")
    return {"n_points":int(mask.sum()),"pearson_log10":pearson,"spearman_log10":spearman}


def mgs_reorth(A, mode, tau=1e-10):
    eps=np.finfo(float).eps; m,n=A.shape; Q=np.zeros((m,n)); R=np.zeros((n,n)); nreo=0
    for k in range(n):
        v=A[:,k].copy()
        for j in range(k):
            R[j,k]=Q[:,j]@v; v-=R[j,k]*Q[:,j]
        xk=np.linalg.norm(v); do=(mode=='always' and k>0)
        if mode=='theory' and k>0:
            do = eps*np.linalg.norm(A[:,k])*math.sqrt(k)/max(xk,1e-300) > tau
        if do:
            nreo+=1
            for j in range(k):
                s=Q[:,j]@v; R[j,k]+=s; v-=s*Q[:,j]
        R[k,k]=np.linalg.norm(v); Q[:,k]=v/R[k,k]
    return Q,nreo


def selective_reorth_demo(rng, trials=150):
    configs=[(100,10,1e8),(200,20,1e8),(300,30,1e10)]
    rows=[]
    for m,n,kappa_A in configs:
        vals={k:[] for k in ['plain','always','theory','nreo_always','nreo_theory']}
        for t in range(trials):
            A=matrix_with_condition(m,n,kappa_A,rng,unit_columns=False)
            Q0,r0=mgs_reorth(A,'never'); Q2,r2=mgs_reorth(A,'always'); Qt,rt=mgs_reorth(A,'theory',tau=np.finfo(float).eps**0.75)
            vals['plain'].append(np.linalg.norm(Q0.T@Q0-np.eye(n),'fro'))
            vals['always'].append(np.linalg.norm(Q2.T@Q2-np.eye(n),'fro'))
            vals['theory'].append(np.linalg.norm(Qt.T@Qt-np.eye(n),'fro'))
            vals['nreo_always'].append(r2); vals['nreo_theory'].append(rt)
        rows.append({"m":m,"n":n,"kappa_A":kappa_A,"trials":trials,
                     "plain_median_fro":float(np.median(vals['plain'])),
                     "always_median_fro":float(np.median(vals['always'])),
                     "theory_median_fro":float(np.median(vals['theory'])),
                     "always_median_reorth_cols":float(np.median(vals['nreo_always'])),
                     "theory_median_reorth_cols":float(np.median(vals['nreo_theory']))})
    return rows


def write_latex_table(rows, path, caption, label):
    keys=list(rows[0].keys()) if rows else []
    with open(path,'w') as f:
        f.write('\\begin{table}[ht]\n\\centering\n\\small\n')
        f.write('\\begin{tabular}{'+'r'*len(keys)+'}\n\\toprule\n')
        f.write(' & '.join(k.replace('_','\\_') for k in keys)+'\\\\\n\\midrule\n')
        for row in rows:
            vals=[]
            for k in keys:
                v=row[k]
                if isinstance(v,float): vals.append(f"{v:.3e}" if ((abs(v)<1e-2 or abs(v)>1e3) and v!=0) else f"{v:.4g}")
                else: vals.append(str(v))
            f.write(' & '.join(vals)+'\\\\\n')
        f.write('\\bottomrule\n\\end{tabular}\n')
        f.write(f'\\caption{{{caption}}}\n\\label{{{label}}}\n\\end{{table}}\n')


def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--outdir',type=Path,default=Path('/mnt/data/extended_model_motivation/results'))
    ap.add_argument('--seed',type=int,default=20260615); ap.add_argument('--scale',choices=['quick','standard','large'],default='standard')
    args=ap.parse_args(); ensure_dirs(args.outdir); rng=np.random.default_rng(args.seed)
    if args.scale=='quick': clt_trials=800; Tfit=30; Teval=80; reo_trials=30
    elif args.scale=='large': clt_trials=10000; Tfit=220; Teval=1000; reo_trials=300
    else: clt_trials=4000; Tfit=100; Teval=350; reo_trials=120
    clt_rows,clt_data=inner_product_error_clt(rng,trials=clt_trials); make_clt_figure(clt_data,clt_rows,args.outdir)
    c_fit,kappa_rows,scores,obs=kappa_validation(rng,args.outdir,Tfit=Tfit,Teval=Teval)
    damage_row=damage_score_analysis(scores,obs,args.outdir)
    reo_rows=selective_reorth_demo(rng,trials=reo_trials)
    summary={"seed":args.seed,"scale":args.scale,"clt":clt_rows,"c_fit":c_fit,"kappa_validation":kappa_rows,"damage_score":damage_row,"selective_reorth":reo_rows}
    with open(args.outdir/'data'/'motivation_summary.json','w') as f: json.dump(summary,f,indent=2)
    write_latex_table(clt_rows,args.outdir/'tables'/'tab_inner_product_normality.tex','Normality diagnostics for standardized float32 inner-product errors.','tab:inner-product-normality')
    write_latex_table(kappa_rows,args.outdir/'tables'/'tab_model_vs_float32.tex','Comparison of float32 MGS and the span-confined Gaussian model.','tab:model-vs-float32')
    write_latex_table([damage_row],args.outdir/'tables'/'tab_damage_score.tex','Correlation between damage score and observed column overlap.','tab:damage-score')
    write_latex_table(reo_rows,args.outdir/'tables'/'tab_selective_reorth_motivation.tex','Selective reorthogonalization motivation using the damage criterion.','tab:selective-reorth-motivation')
    with open(args.outdir/'notes'/'motivation_report.md','w') as f:
        f.write('# Motivation simulations for Gaussian orthogonalization-error model\n\n')
        f.write(f'Scale: {args.scale}; seed: {args.seed}.\n\n')
        f.write(f'Fitted constant in sigma_k = c u32 ||a_k||: c={c_fit:.4g}.\n\n')
        f.write(f"Damage-score Spearman correlation: {damage_row['spearman_log10']:.3f}.\n")
    print(json.dumps(summary,indent=2))

if __name__=='__main__': main()
