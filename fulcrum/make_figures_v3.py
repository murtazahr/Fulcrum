"""Generate all publication figures for the revised Fulcrum manuscript (v3)
from privacy-clean experimental artifacts in analysis/v3/.
"""
from __future__ import annotations
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FuncFormatter, NullFormatter

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
DATA = os.path.join(ROOT, "analysis", "v3")
OUT = "/home/antigravity/murtazahr/Fulcrum-Paper/figures"
os.makedirs(OUT, exist_ok=True)

COL = 5.48  # acmart acmsmall text width (395.82pt = 5.48in)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Nimbus Roman", "DejaVu Serif"],
    "mathtext.fontset": "stix",
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
    "legend.fontsize": 7.6, "xtick.labelsize": 8, "ytick.labelsize": 8,
    "axes.linewidth": 0.6, "grid.linewidth": 0.4, "lines.linewidth": 1.3,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "axes.grid": True, "grid.alpha": 0.3, "axes.axisbelow": True,
    "legend.frameon": True, "legend.framealpha": 0.92,
    "legend.edgecolor": "0.8", "legend.borderpad": 0.35,
    "figure.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
})

C_F, C_U, C_R, C_H, C_L = "#1b4f72", "#a93226", "#7f8c8d", "#b9770e", "#1e8449"


def _plain_log_ticks(ax, ticks):
    ax.set_xticks(ticks)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: f"{v:g}"))
    ax.xaxis.set_minor_formatter(NullFormatter())
    ax.xaxis.set_minor_locator(plt.NullLocator())


def _load(fn):
    with open(os.path.join(DATA, fn)) as f:
        return json.load(f)


def _by_profile(fn, spread, eps_target=1.0):
    rows = [r for r in _load(fn) if abs(r["spread"] - spread) < 1e-9 and r.get("eps_target") == eps_target]
    by, deltas = {}, {}
    for r in rows:
        by.setdefault(r["profile"], {}).setdefault(r["mode"], {})[r["seed"]] = r["acc"]
        deltas.setdefault(r["profile"], []).append(r["delta"])
    out = []
    for p, modes in by.items():
        seeds = sorted(set.intersection(*(set(v) for v in modes.values())))
        u = np.array([modes["uniform"][s] for s in seeds])
        mean, sem = {}, {}
        for m in modes:
            g = 100.0 * (np.array([modes[m][s] for s in seeds]) - u)
            mean[m] = float(g.mean())
            sem[m] = float(g.std(ddof=1) / np.sqrt(len(g))) if len(g) > 1 else 0.0
        out.append((float(np.mean(deltas[p])), mean, sem, p))
    return sorted(out, key=lambda x: x[0])


def fig_gain(spread, outname, note, eps_target=1.0):
    fig, axes = plt.subplots(1, 2, figsize=(COL, 2.35), sharey=True)
    series = [
        ("random",  C_R, "s", "--", 1.3, "Misallocated"),
        ("sqrt_m",  C_H, "^", "-",  3.2, r"Heuristic $\sigma\propto 1/\sqrt{m}$"),
        ("fulcrum", C_F, "o", "-",  1.5, "Fulcrum (optimal)"),
    ]
    files = [("main_cifar.json", "(a) CIFAR-10, ResNet-18"),
             ("main_agnews.json", "(b) AG News, MiniLM")]
    for ax, (fn, title) in zip(axes, files):
        rec = _by_profile(fn, spread, eps_target=eps_target)
        d = np.array([x[0] for x in rec])
        ax.axhline(0, color="0.35", lw=0.7, zorder=1)
        for k, (mode, col, mk, ls, lw, lab) in enumerate(series):
            y = np.array([x[1][mode] for x in rec])
            e = np.array([x[2][mode] for x in rec])
            if mode == "sqrt_m":
                ax.plot(d, y, ls=ls, color=col, lw=lw, alpha=0.32, solid_capstyle="round", zorder=2, label=lab)
                ax.plot(d, y, marker=mk, ms=3.4, ls="none", color=col, alpha=0.95, zorder=2.5)
            else:
                ax.errorbar(d, y, yerr=e, marker=mk, ms=3.8, ls=ls, color=col, lw=lw,
                            capsize=2, elinewidth=0.8, zorder=2 + k, label=lab)
        if note == "equal":
            nul = d < 1e-9
            ax.scatter(d[nul], np.array([x[1]["fulcrum"] for x in rec])[nul],
                       s=74, facecolors="none", edgecolors=C_F, lw=1.2, zorder=9)
        ax.set_xlabel(r"exposure dispersion $\delta$")
        ax.set_title(title, pad=3)
    axes[0].set_ylabel("accuracy gain over\nuniform allocation (pp)")
    axes[0].legend(loc="upper left", handlelength=2.1)
    fig.subplots_adjust(wspace=0.07)
    fig.savefig(os.path.join(OUT, outname))
    plt.close(fig)
    print("wrote", outname)


def fig_privacy_utility():
    fig, axes = plt.subplots(1, 2, figsize=(COL, 2.45), sharey=True)
    panels = [("pu_cifar.json", "(a) CIFAR-10, severe profile"),
              ("pu_agnews.json", "(b) AG News, severe profile")]
    for ax, (fn, title) in zip(axes, panels):
        rows = _load(fn)
        ref_np = np.mean([r["acc"] for r in rows if r["mode"] == "non_private"])
        ref_lo = np.mean([r["acc"] for r in rows if r["mode"] == "local_only"])
        for mode, lbl, col, mk in [("fulcrum", "Fulcrum", C_F, "o"),
                                   ("uniform", "Uniform", C_U, "s")]:
            by = {}
            for r in rows:
                if r["mode"] == mode:
                    by.setdefault(r["target_eps"], []).append((r["eps"], r["acc"]))
            xs, ys, es = [], [], []
            for k in sorted(by):
                e_vals = [v[0] for v in by[k]]
                a_vals = np.array([v[1] for v in by[k]])
                xs.append(float(np.mean(e_vals)))
                ys.append(float(a_vals.mean()))
                es.append(float(a_vals.std(ddof=1) / np.sqrt(len(a_vals))))
            ax.errorbar(xs, ys, yerr=es, marker=mk, ms=3.5, color=col, lw=1.35,
                        capsize=2, elinewidth=0.75, label=lbl)
        ax.axhline(ref_np, color="0.25", lw=0.85, ls=":", label="Non-private HFL")
        ax.axhline(ref_lo, color=C_L, lw=0.95, ls="--", label="Local-only mean")
        ax.set_xscale("log")
        _plain_log_ticks(ax, [0.25, 0.5, 1, 2, 4, 10, 25])
        ax.set_xlabel(r"worst-case $\varepsilon$ ($\delta_{\mathrm{DP}}=10^{-5}$)")
        ax.set_title(title, pad=3)
        ax.set_ylim(0.46, 0.93)
    axes[0].set_ylabel("test accuracy")
    axes[1].legend(loc="lower right", fontsize=7.2, handlelength=1.8)
    fig.subplots_adjust(wspace=0.07)
    fig.savefig(os.path.join(OUT, "fig_privacy_utility.pdf"))
    plt.close(fig)
    print("wrote fig_privacy_utility.pdf")


def fig_leverage():
    sys.path.insert(0, HERE)
    from lateral_mi import ell, saturation
    fig, ax = plt.subplots(figsize=(COL, 2.55))
    ms = [0, 1, 2, 4, 9, 19, 49]
    for kap, col, mk in [(5, "#7fb3d5", "^"), (20, C_F, "o"), (100, "#0b2545", "s")]:
        ax.plot([m + 1 for m in ms], [ell(m, kap, n_mc=10000) for m in ms],
                marker=mk, ms=3.6, color=col, label=fr"$\kappa={kap}$")
        ax.axhline(saturation(kap, n_mc=60000), color=col, lw=0.7, ls=":", alpha=0.85)
    ax.set_xscale("log")
    _plain_log_ticks(ax, [1, 2, 3, 5, 10, 20, 50])
    ax.set_xlabel(r"organizational group size $|G_i|$")
    ax.set_ylabel(r"lateral correlation bound $\ell_i$ (nats)")
    ax.set_xlim(0.9, 60)
    ax.legend(loc="lower right", title="within-group\ncoupling", title_fontsize=7.2, handlelength=1.9)
    fig.savefig(os.path.join(OUT, "fig_leverage.pdf"))
    plt.close(fig)
    print("wrote fig_leverage.pdf")


def fig_attack_eval():
    d = _load("attack_eval.json")
    p2 = d["part2_targeted_silo_attack"]
    sizes = d["region_sizes"]
    x = np.arange(len(sizes))
    labels = [f"$r_{i+1}$\n({m})" for i, m in enumerate(sizes)]

    fig, axes = plt.subplots(1, 2, figsize=(COL, 2.55))
    # Panel (a): ROC-AUC across regions at eps=1.0 vs non-private
    ax = axes[0]
    for arm, lbl, col, mk, ls in [
        ("non_private", "Non-private HFL", "0.25", "D", ":"),
        ("uniform_eps1", r"Uniform ($\varepsilon=1.0$)", C_U, "s", "--"),
        ("fulcrum_eps1", r"Fulcrum ($\varepsilon=1.0$)", C_F, "o", "-"),
    ]:
        y = [r["empirical_auc"] for r in p2[arm]]
        ax.plot(x, y, marker=mk, ms=4.0, color=col, ls=ls, lw=1.4, label=lbl)
    ax.axhline(0.5, color="0.55", lw=0.7, ls="-.")
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_xlabel("region (silo count)")
    ax.set_ylabel("distinguishing ROC-AUC")
    ax.set_ylim(0.45, 1.05)
    ax.set_title("(a) Targeted silo distinguishing attack", pad=4)
    ax.legend(loc="center right", fontsize=7.0, handlelength=1.8)

    # Panel (b): Accuracy advantage vs Pinsker bound at eps=1.0
    ax = axes[1]
    u_adv = [max(0.0, r["empirical_acc_adv"]) for r in p2["uniform_eps1"]]
    f_adv = [max(0.0, r["empirical_acc_adv"]) for r in p2["fulcrum_eps1"]]
    u_pin = [r["pinsker_bound"] for r in p2["uniform_eps1"]]
    f_pin = [r["pinsker_bound"] for r in p2["fulcrum_eps1"]]
    ax.plot(x, u_pin, marker="s", ms=3.4, color=C_U, ls=":", lw=1.1, alpha=0.85, label="Pinsker bound (Uniform)")
    ax.plot(x, f_pin, marker="o", ms=3.4, color=C_F, ls=":", lw=1.1, alpha=0.85, label="Pinsker bound (Fulcrum)")
    ax.plot(x, u_adv, marker="s", ms=4.0, color=C_U, ls="-", lw=1.4, label="Empirical adv. (Uniform)")
    ax.plot(x, f_adv, marker="o", ms=4.0, color=C_F, ls="-", lw=1.4, label="Empirical adv. (Fulcrum)")
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_xlabel("region (silo count)")
    ax.set_ylabel("accuracy advantage over prior")
    ax.set_ylim(-0.005, 0.215)
    ax.set_title("(b) Empirical risk vs. Pinsker bound", pad=4)
    ax.legend(loc="upper left", fontsize=6.6, handlelength=1.7, ncol=1)

    fig.subplots_adjust(wspace=0.40)
    fig.savefig(os.path.join(OUT, "fig_attack_eval.pdf"))
    plt.close(fig)
    print("wrote fig_attack_eval.pdf")


if __name__ == "__main__":
    which = sys.argv[1:] or ["gain", "pu", "lev", "attack"]
    if "gain" in which:
        fig_gain(0.0, "fig_gain_equal.pdf", "equal", eps_target=1.0)
        fig_gain(0.6, "fig_gain_lognormal.pdf", "lognormal", eps_target=1.0)
    if "pu" in which:
        fig_privacy_utility()
    if "lev" in which:
        fig_leverage()
    if "attack" in which:
        fig_attack_eval()
