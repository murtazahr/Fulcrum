"""Print clean summary tables of all v3 privacy-clean experimental artifacts."""
from __future__ import annotations
import json, os
import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "analysis", "v3")


def load(fn):
    with open(os.path.join(DATA, fn)) as f:
        return json.load(f)


def summarize_main(fn, label):
    rows = load(fn)
    print(f"\n================ {label} ================")
    for spread in (0.0, 0.6):
        print(f"\n--- spread = {spread} ---")
        profs = sorted(set(r["profile"] for r in rows if abs(r["spread"] - spread) < 1e-9))
        for p in profs:
            sub = [r for r in rows if abs(r["spread"] - spread) < 1e-9 and r["profile"] == p]
            d_mean = float(np.mean([r["delta"] for r in sub]))
            lo = [r for r in sub if r["mode"] == "local_only"]
            np_r = [r for r in sub if r["mode"] == "non_private"]
            print(f"  Profile: {p} (delta={d_mean:.3f})")
            print(f"    non_private: global={np.mean([r['acc'] for r in np_r]):.4f} local_dist={np.mean([r['acc_local_dist'] for r in np_r]):.4f}")
            print(f"    local_only : global={np.mean([r['acc'] for r in lo]):.4f} p25={np.mean([r['acc_p25'] for r in lo]):.4f} smallQ={np.mean([r['acc_small_q'] for r in lo]):.4f} local_dist={np.mean([r['acc_local_dist'] for r in lo]):.4f}")
            for eps_t in (1.0, 2.0, 4.0):
                by_m = {}
                for r in sub:
                    if r.get("eps_target") == eps_t:
                        by_m.setdefault(r["mode"], []).append(r)
                u_acc = np.array([r["acc"] for r in sorted(by_m["uniform"], key=lambda x: x["seed"])])
                parts = []
                for m in ("fulcrum", "uniform", "sqrt_m", "size_prop", "random"):
                    arr = sorted(by_m[m], key=lambda x: x["seed"])
                    a = np.array([r["acc"] for r in arr])
                    diff = 100.0 * (a - u_acc)
                    sem = diff.std(ddof=1) / np.sqrt(len(diff))
                    fb = np.mean([r["frac_beat_local_global"] for r in arr]) * 100.0
                    fbl = np.mean([r["frac_beat_local_dist"] for r in arr]) * 100.0
                    parts.append(f"{m}:{a.mean():.4f}({diff.mean():+.2f}±{sem:.2f}pp, >locG:{fb:.0f}%, >locD:{fbl:.0f}%)")
                U_f = np.mean([r["U"] for r in by_m["fulcrum"]])
                U_u = np.mean([r["U"] for r in by_m["uniform"]])
                saved = 100.0 * (1.0 - U_f / U_u)
                print(f"    eps={eps_t:.1f} (saved={saved:.2f}%): " + " | ".join(parts))


def summarize_broader():
    rows = load("broader_models.json")
    print("\n================ BROADER MODELS (T=20) ================")
    tasks = sorted(set(r["task"] for r in rows))
    for t in tasks:
        sub_t = [r for r in rows if r["task"] == t]
        d_val = sub_t[0]["d"]
        print(f"\nTask: {t} (d={d_val}, T={sub_t[0]['T']})")
        for spread in (0.0, 0.6):
            for p in ("null: balanced 6 eq", "mild  6/6/6/3/3", "severe 15/5/2/1/1"):
                sub = [r for r in sub_t if abs(r["spread"] - spread) < 1e-9 and r["profile"] == p]
                if not sub:
                    continue
                lo = np.mean([r["acc"] for r in sub if r["mode"] == "local_only"])
                np_a = np.mean([r["acc"] for r in sub if r["mode"] == "non_private"])
                d_mean = np.mean([r["delta"] for r in sub])
                eps_vals = sorted(set(r["eps_target"] for r in sub if r["eps_target"] is not None))
                print(f"  sp={spread} {p:<20} (d={d_mean:.3f}) nonpriv={np_a:.4f} local={lo:.4f}")
                for e in eps_vals:
                    by_m = {}
                    for r in sub:
                        if r["eps_target"] == e:
                            by_m.setdefault(r["mode"], []).append(r)
                    u = np.array([r["acc"] for r in sorted(by_m["uniform"], key=lambda x: x["seed"])])
                    f = np.array([r["acc"] for r in sorted(by_m["fulcrum"], key=lambda x: x["seed"])])
                    h = np.array([r["acc"] for r in sorted(by_m["sqrt_m"], key=lambda x: x["seed"])])
                    rd = np.array([r["acc"] for r in sorted(by_m["random"], key=lambda x: x["seed"])])
                    g_f = 100.0 * (f - u)
                    g_h = 100.0 * (h - u)
                    g_r = 100.0 * (rd - u)
                    print(f"    eps={e:.1f}: F={f.mean():.4f} ({g_f.mean():+.2f}±{g_f.std(ddof=1)/np.sqrt(len(g_f)):.2f}) | "
                          f"U={u.mean():.4f} | 1/sqrt(m)={h.mean():.4f} ({g_h.mean():+.2f}) | rand={rd.mean():.4f} ({g_r.mean():+.2f})")


def summarize_attack():
    d = load("attack_eval.json")
    print("\n================ PROPERTY INFERENCE ATTACKS ================")
    print("Part 1 (Region-level MAE & Threshold AUC):")
    for arm, regs in d["part1_region_attack"].items():
        s = " | ".join(f"m={r['region_size']}:MAE={r['mae']:.3f}(base {r['prior_mae']:.3f}),AUC={r['auc']:.3f}" for r in regs)
        print(f"  {arm:<14}: {s}")
    print("\nPart 2 (Targeted Silo Distinguishing Game with D_{-i}):")
    for arm, regs in d["part2_targeted_silo_attack"].items():
        s = " | ".join(f"m={r['region_size']}:AUC={r['empirical_auc']:.3f},adv={r['empirical_acc_adv']:+.3f}(pin={r['pinsker_bound'] if r['pinsker_bound'] is None else round(r['pinsker_bound'],3)})" for r in regs)
        print(f"  {arm:<14}: {s}")


if __name__ == "__main__":
    summarize_main("main_cifar.json", "MAIN BINARY CIFAR-10")
    summarize_main("main_agnews.json", "MAIN BINARY AG NEWS")
    summarize_broader()
    summarize_attack()
