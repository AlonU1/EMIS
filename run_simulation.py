"""Runs all the cases of the Monte Carlo simulation and writes the numbers reported in the paper.

  python run_simulation.py              # 5,000 simulations per case (about 3-5 minutes)
  python run_simulation.py --n 1000     # quick check

Writes results/summary.txt (the numbers as text), results/results.json (the same numbers) and
results/curves.json (the curves of the figure, read by plot_figure.py).
"""
import argparse
import json
import os
import time
from math import sqrt

import numpy as np

from mc_model import K_GRID, calendar_tables, lab_inputs, load_lab, load_pours, simulate, summary

HERE = os.path.dirname(os.path.abspath(__file__))
THRESHOLD = 28.0                    # MPa, 70% of the specified strength of 40 MPa
MARGIN = 1.3                        # margin factor examined in the paper
RATES = (6.9, 12.9)                 # constant strength-gain rates (MPa/day) used for comparison

# The base case and the nine alternative cases whose range is shaded in panel (a) of the figure
ALTERNATIVE_CASES = ["base", "T24", "T35", "error_x1.25", "rho_0.2", "rho_0.8", "noise", "error_vs_strength",
                     "one_batch", "no_offset"]


def cases(lab):
    T = THRESHOLD
    return {
        "base": dict(T=T),
        "T24": dict(T=24.0),                                        # other thresholds
        "T35": dict(T=35.0),
        "error_x1.25": dict(T=T, error_scale=1.25),                 # errors 25% larger, margin unchanged
        "rho_0.2": dict(T=T, rho_day=0.2),                          # correlation over one day
        "rho_0.8": dict(T=T, rho_day=0.8),
        "noise": dict(T=T, noise=1.0),                              # noise of 1 MPa in each reading
        "error_vs_strength": dict(T=T, bias=lab["error_vs_strength"]),   # error depending on strength
        "one_batch": dict(T=T, batches=[len(lab["batches"]) - 1]),  # strength curve of the last batch only
        "no_offset": dict(T=T, tau=0.0, sigma_w=lab["sigma"]),      # no common offset of the pour
        # stress cases, outside the laboratory data
        "stress_6h": dict(T=T, corr_hours=6.0),                     # correlation time of 6 h
        "stress_plus2": dict(T=T, bias=(2.0, 0.0)),                 # constant over-estimation of 2 MPa
        # post-tensioning on the day of the notification only if it came before the cut-off hour
        "cutoff_14": dict(T=T, cutoff_hour=14.0),
        "cutoff_10": dict(T=T, cutoff_hour=10.0),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--n", type=int, default=5000, help="number of simulations per case (default 5000)")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default=os.path.join(HERE, "results"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    start = time.time()

    lab = lab_inputs(load_lab(os.path.join(HERE, "data", "lab_comparison.csv")))
    calendar = calendar_tables(load_pours(os.path.join(HERE, "data", "pours.csv")))
    run = lambda **kw: simulate(lab, calendar, n=args.n, seed=args.seed, **kw)
    T, sigma = THRESHOLD, lab["sigma"]

    # ------------------------------------------------------------------------------------------ simulations
    results = {name: run(**kw) for name, kw in cases(lab).items()}

    # accuracy sweep: both error components scaled to a total standard deviation s, margin 1.3 s
    sweep = {s: summary(run(T=T, error_scale=s / sigma, margin_sigma=s), MARGIN)
             for s in (1.0, 1.5, 2.0, 2.6, 3.0, 3.5)}
    sweep[round(sigma, 2)] = summary(results["base"], MARGIN)

    # calibration to the project mix: offset known, or estimated from six cubes; margin 1.3 x remaining SD
    sw, swa = lab["sigma_w"], lab["sigma_w_anova"]
    tau6 = swa / sqrt(6)
    calibration = {
        f"offset known, sigma_w {sw:.2f}": summary(run(T=T, tau=0.0, sigma_w=sw, margin_sigma=sw), MARGIN),
        f"offset known, sigma_w {swa:.2f}": summary(run(T=T, tau=0.0, sigma_w=swa, margin_sigma=swa), MARGIN),
        "offset from six cubes": summary(run(T=T, tau=tau6, sigma_w=swa, margin_sigma=sqrt(tau6 ** 2 + swa ** 2)),
                                         MARGIN),
    }

    # split of the error between the pour offset and the time-varying part (total standard deviation and margin
    # unchanged): share of the offset in the variance from 0 to 100%, correlation of the rest 0.2-0.8 over one day
    split = {}
    for share in (0.0, 0.25, 0.5, 0.75, 1.0):
        for rho in ((0.2, 0.5, 0.8) if share < 1 else (0.5,)):
            r = run(T=T, tau=sigma * sqrt(share), sigma_w=sigma * sqrt(1 - share), rho_day=rho)
            split[f"offset {100 * share:.0f}%, correlation {rho}"] = summary(r, MARGIN)

    # ------------------------------------------------------------------------------------------ summary
    S = {name: {str(k): summary(r, k) for k in (0.0, 1.0, MARGIN, 1.645)} for name, r in results.items()}
    m = str(MARGIN)
    span = lambda k, key: (min(S[c][k][key] for c in ALTERNATIVE_CASES), max(S[c][k][key] for c in ALTERNATIVE_CASES))
    total = lambda key, same_day=False: sum(p[key] for p in calendar if p["same_day"] or not same_day)
    lines = []
    say = lambda s="": (print(s), lines.append(s))

    say(f"Monte Carlo simulation of the approval process: {args.n:,} simulations of the {len(calendar)} pours, "
        f"seed {args.seed}")
    say(f"Laboratory errors: sigma {sigma:.2f} MPa; pour offset tau {lab['tau']:.2f}, time-varying sigma_w {sw:.2f} "
        f"(within batches {swa:.2f}); batch means " + ", ".join(f"{b} {v:+.2f}" for b, v in lab["batch_means"].items()))
    a, c = lab["error_vs_strength"]
    say(f"Error depending on strength: error = {a:.2f} {c:+.3f} x strength")
    say(f"Pours: gained {total('gain4_actual')}/{total('gain5_actual')} working days (4-/5-day rule), potential "
        f"{total('gain4_potential')}/{total('gain5_potential')}; the {sum(p['same_day'] for p in calendar)} pours "
        f"post-tensioned on the potential date carry {total('gain4_actual', True)} and {total('gain5_actual', True)}")
    say(f"Pours, net of late post-tensioning: {total('net4_actual')}/{total('net5_actual')} working days")
    say()
    b0, b1 = S["base"]["0.0"], S["base"][m]
    say(f"Base case, T = {T:.0f} MPa (in brackets: range over the base and nine alternative cases)")
    for label, k, b in (("No margin", "0.0", b0), (f"Margin {MARGIN} sigma", m, b1)):
        lo, hi = span(k, "below_notification")
        say(f"  {label}: strength below T at notification {b['below_notification']:.1f}% ({lo:.1f}-{hi:.1f})")
        lo, hi = span(k, "below_pt")
        say(f"  {label}: strength below T at post-tensioning {b['below_pt']:.1f}% ({lo:.1f}-{hi:.1f})")
    say(f"  No margin: 5th percentile of strength/T at post-tensioning {b0['ratio_p5']:.2f}")
    lo, hi = span(m, "delay_median")
    say(f"  Delay of the notification, {MARGIN} sigma: median {b1['delay_median']:.2f} days (interquartile range "
        f"{b1['delay_q25']:.2f}-{b1['delay_q75']:.2f}); medians of the cases {lo:.2f}-{hi:.2f}; constant rate "
        f"{MARGIN * sigma / RATES[1]:.2f}-{MARGIN * sigma / RATES[0]:.2f}")
    say(f"  Working days gained, no margin -> {MARGIN} sigma: 4-day rule {b0['gain4'][1]:.0f} -> {b1['gain4'][1]:.0f} "
        f"(10-90%: {b1['gain4'][0]:.0f}-{b1['gain4'][2]:.0f}); 5-day rule {b0['gain5'][1]:.0f} -> "
        f"{b1['gain5'][1]:.0f} ({b1['gain5'][0]:.0f}-{b1['gain5'][2]:.0f})")
    say(f"  Net of late post-tensioning: 4-day rule {b0['net4']:.0f} -> {b1['net4']:.0f}; 5-day rule "
        f"{b0['net5']:.0f} -> {b1['net5']:.0f}")
    say()
    row = lambda x: (f"below T {x['below_notification']:.1f}% / {x['below_pt']:.1f}% (notification / post-tensioning), "
                     f"delay {x['delay_median']:.2f} d, gains {x['gain4'][1]:.0f}/{x['gain5'][1]:.0f}, net {x['net4']:.0f}/{x['net5']:.0f}")
    say(f"Stress cases and cut-off, margin {MARGIN} sigma (no margin in brackets)")
    for name, label in (("stress_6h", "correlation time 6 h"), ("stress_plus2", "over-estimation +2 MPa"),
                        ("cutoff_14", "cut-off 14:00"), ("cutoff_10", "cut-off 10:00")):
        x0 = S[name]["0.0"]
        say(f"  {label:23s} {row(S[name][m])} ({x0['below_notification']:.1f}% / {x0['below_pt']:.1f}%, gains "
            f"{x0['gain4'][1]:.0f}/{x0['gain5'][1]:.0f})")
    say()
    say(f"Accuracy sweep (both error components scaled, margin {MARGIN} sigma)")
    for s, x in sorted(sweep.items()):
        say(f"  sigma {s:4.2f}: {row(x)}")
    say()
    say(f"Calibration to the project mix (margin {MARGIN} x remaining standard deviation)")
    for label, x in calibration.items():
        say(f"  {label:27s} {row(x)}")
    say()
    say(f"Split of the error between pour offset and time-varying part (total {sigma:.2f} MPa, margin {MARGIN} sigma)")
    for label, x in split.items():
        say(f"  {label:29s} {row(x)}")
    lim = lambda key: (min(x[key] for x in split.values()), max(x[key] for x in split.values()))
    say("  range: below T {:.0f}-{:.0f}% at notification, ".format(*lim("below_notification"))
        + "{:.0f}-{:.0f}% at post-tensioning, ".format(*lim("below_pt"))
        + "median delay {:.1f}-{:.1f} d".format(*lim("delay_median")))
    say()
    say(f"Run time {time.time() - start:.0f} s")

    # ------------------------------------------------------------------------------------------ files
    with open(os.path.join(args.out, "summary.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    with open(os.path.join(args.out, "results.json"), "w") as f:
        json.dump(dict(n=args.n, seed=args.seed,
                       lab={k: v for k, v in lab.items() if k != "curves"},
                       cases=S, sweep={str(k): v for k, v in sweep.items()}, calibration=calibration, error_split=split),
                  f, indent=1, default=float)

    base = results["base"]
    alt = [results[name] for name in ALTERNATIVE_CASES]
    pct = lambda arrays, p: [float(np.percentile(x, p)) for x in arrays]
    band = lambda key: dict(low=(100 * np.min([r[key] for r in alt], 0)).tolist(),
                            high=(100 * np.max([r[key] for r in alt], 0)).tolist())
    with open(os.path.join(args.out, "curves.json"), "w") as f:
        json.dump(dict(
            k=K_GRID.tolist(), sigma=sigma, rates=RATES,
            below_notification=dict(base=(100 * base["below_notification"]).tolist(), **band("below_notification")),
            below_pt=dict(base=(100 * base["below_pt"]).tolist(), **band("below_pt")),
            delay=dict(q25=pct(base["delay"], 25), median=pct(base["delay"], 50), q75=pct(base["delay"], 75)),
            gain4=dict(p10=pct(base["gain4"], 10), median=pct(base["gain4"], 50), p90=pct(base["gain4"], 90)),
            gain5=dict(p10=pct(base["gain5"], 10), median=pct(base["gain5"], 50), p90=pct(base["gain5"], 90))),
            f, indent=1)
    print(f"Results written to {args.out}")


if __name__ == "__main__":
    main()
