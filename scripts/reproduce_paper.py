#!/usr/bin/env python3
"""Recompute the LASSI-EE paper's results from the released per-trial records.

Dearing et al., "LASSI-EE: LLM-based automated refactoring of parallel
scientific codes for energy efficiency," EESP '26 (SC26), doi:10.1109/SCW72768.2026.00196.

Reads paper_data/per_trial/*.csv (22 applications x 2 GPUs x 30 trials),
recomputes Table IV (which contains every Table II row), Table V (which
contains every Table III row) and the main numeric claims in the text, and
compares each value with the number printed in the paper
(paper_data/paper_values/*.csv and the CLAIMS list below).

Status per value:
  MATCH  equal to the printed value within its rounding (+/- 0.05)
  CLOSE  small difference (see tolerances below), e.g. Monte Carlo noise in
         the paper's energy-reduction@k values for k = 3 and 5
  KNOWN  a documented difference, explained in paper_data/README.md
  DIFF   anything else (exit status 1)

Usage (from the repository root):
  python scripts/reproduce_paper.py            # summary + KNOWN/DIFF lines
  python scripts/reproduce_paper.py --show-close
  python scripts/reproduce_paper.py --verbose  # every comparison
  python scripts/reproduce_paper.py --out report.csv

Only pandas and numpy are required.
"""

import argparse
import glob
import os
import re
import sys
from math import comb

import numpy as np
import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.path.join(ROOT, "paper_data")
K_VALUES = (1, 3, 5)

# The paper prints "matrix-rotate"; the application folder is stu-matrix-rotate.
PAPER_NAME = {"stu-matrix-rotate": "matrix-rotate"}

ROUNDING_TOL = 0.051          # printed values carry one decimal
CLOSE_TOL_TABLE4 = 1.5        # absolute units (J, W, s, %, min) or pp
CLOSE_TOL_ERK = 3.0           # pp; paper's k=3/5 values came from an unseeded Monte Carlo
CLOSE_TOL_ERK_DELTA = 5.0     # pp; a difference of two independent Monte Carlo estimates
CLOSE_TOL_CLAIM = 1.5         # pp

# Documented differences between the per-trial records and the printed paper.
KNOWN = {
    ("Table IV", "keogh", "A100", "source_energy_J"):
        "paper's source average for keogh/A100 was taken over a subset of trials",
    ("Table IV", "keogh", "A100", "source_power_W"):
        "paper's source average for keogh/A100 was taken over a subset of trials",
    ("Table IV", "keogh", "A100", "energy_delta_pct"):
        "follows from the keogh/A100 source average",
    ("Table IV", "keogh", "A100", "power_delta_pct"):
        "follows from the keogh/A100 source average",
}


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def load_trials():
    """Return {(app, gpu): DataFrame of the 30 trials}."""
    files = sorted(glob.glob(os.path.join(DATA, "per_trial", "lassi-ee_pipeline_data_*.csv")))
    if not files:
        sys.exit(f"No per-trial CSVs found under {os.path.join(DATA, 'per_trial')}")
    out = {}
    for f in files:
        m = re.match(r"lassi-ee_pipeline_data_(AMD-MI100|NVIDIA-A100)_(o4mini|gpt5)_(.+)\.csv$",
                     os.path.basename(f))
        if not m:
            sys.exit(f"Unexpected file name: {f}")
        gpu = "MI100" if m.group(1).startswith("AMD") else "A100"
        coder, app = m.group(2), m.group(3)
        # keep_default_na=False: the string "None" in lassiee_optimization_methods is meaningful.
        df = pd.read_csv(f, encoding="utf-8", encoding_errors="replace",
                         keep_default_na=False, na_values=[""])
        df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
        df = df[pd.to_numeric(df["trial_number"], errors="coerce").notna()].copy()
        for c in df.columns:
            if c.endswith(("_J", "_W", "_s", "_diff", "_min", "corrections", "iterations")) \
                    or c in ("lassiee_selfcorrections", "lassiee_eeiterations"):
                df[c] = pd.to_numeric(df[c], errors="coerce")
        df.attrs["coder"] = coder
        out[(app, gpu)] = df
    return out


def improved_mask(df):
    """Trials that passed screening and where LASSI-EE kept a generated version.

    The pipeline records the source as the best version with the label "None"
    (HeCBench runs) or "SOURCE" (miniApp runs) in lassiee_optimization_methods.
    This is the condition used for the conditional averages in Tables II and IV.
    """
    source_label = "SOURCE" if df.attrs["coder"] == "gpt5" else "NONE"
    methods = df["lassiee_optimization_methods"].astype(str).str.strip().str.upper()
    return (df["lassiee_valid"] == "VALID") & (methods != source_label)


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def table4_row(df):
    valid = df["lassiee_valid"] == "VALID"
    cond = df[improved_mask(df)]
    e0, p0, t0 = (df[c].mean() for c in ("source_v0_energy_J", "source_v0_avg_power_W", "source_v0_runtime_s"))
    e1, p1, t1 = (cond[c].mean() for c in ("lassiee_energy_J", "lassiee_avg_power_W", "lassiee_runtime_s"))
    vb = df[valid]
    best = vb[vb["lassiee_energy_diff"] == vb["lassiee_energy_diff"].min()]   # ties kept
    return {
        "source_energy_J": e0, "lassiee_energy_J": e1, "energy_delta_pct": 100 * (e1 - e0) / e0,
        "source_power_W": p0, "lassiee_power_W": p1, "power_delta_pct": 100 * (p1 - p0) / p0,
        "source_runtime_s": t0, "lassiee_runtime_s": t1, "runtime_delta_pct": 100 * (t1 - t0) / t0,
        "pass_rate_pct": 100 * valid.sum() / len(df),
        "best_trial_selfcorrections": sorted(set(best["lassiee_selfcorrections"])),
        "best_trial_ee_iterations": sorted(set(best["lassiee_eeiterations"])),
        "avg_pipeline_time_min": df["pipeline_runtime_min"].mean(),
    }


def pass_at_k(n, c, k):
    if c == 0:
        return 0.0
    return 1.0 - comb(n - c, k) / comb(n, k)


def expected_energy_reduction_at_k(df, stage, k):
    """Eq. 1, computed exactly rather than by Monte Carlo.

    pass@k (over all n trials) times E[max of k draws, with replacement, from
    the clipped reductions max(0, (E_src - E_i) / E_src) of the trials that
    passed screening], with E_src the mean source energy over all trials.
    """
    n = len(df)
    ok = (df[f"{stage}_valid"] == "VALID") & df[f"{stage}_energy_J"].notna()
    c = int((df[f"{stage}_valid"] == "VALID").sum())
    e_src = df["source_v0_energy_J"].mean()
    r = np.sort(np.maximum((e_src - df.loc[ok, f"{stage}_energy_J"].to_numpy()) / e_src, 0.0))
    m = len(r)
    if m == 0:
        return 0.0
    i = np.arange(1, m + 1)
    e_max = float((r * ((i / m) ** k - ((i - 1) / m) ** k)).sum())
    return pass_at_k(n, c, k) * e_max


# ---------------------------------------------------------------------------
# Comparison bookkeeping
# ---------------------------------------------------------------------------
class Report:
    def __init__(self):
        self.rows = []

    def add(self, element, app, gpu, metric, computed, paper, close_tol):
        key = (element, app, gpu, metric)
        if isinstance(computed, list):            # tie: any tied value may be the printed one
            diffs = [abs(v - paper) for v in computed]
            best = computed[int(np.argmin(diffs))]
            shown = "/".join(f"{v:g}" for v in computed)
            computed, diff = best, min(diffs)
        else:
            shown, diff = f"{computed:.3f}", abs(computed - paper)
        if diff <= ROUNDING_TOL:
            status = "MATCH"
        elif key in KNOWN:
            status = "KNOWN"
        elif diff <= close_tol:
            status = "CLOSE"
        else:
            status = "DIFF"
        self.rows.append(dict(element=element, app=app, gpu=gpu, metric=metric, paper=paper,
                              computed=shown, abs_diff=round(diff, 3), status=status,
                              note=KNOWN.get(key, "")))

    def frame(self):
        return pd.DataFrame(self.rows)


# Text claims: (description, paper value, function of the recomputed tables)
def text_claims(t4, erk, pk):
    pairs = len(t4)
    frac = lambda m: 100 * m.sum() / pairs
    e, p, t = t4["energy_delta_pct"], t4["power_delta_pct"], t4["runtime_delta_pct"]
    cross = lambda stage, k: erk[(erk.stage == stage) & (erk.k == k)].groupby("gpu").value.mean().mean() * 100
    by_gpu = t4.groupby("gpu")[["energy_delta_pct", "power_delta_pct", "runtime_delta_pct"]].mean()
    both = by_gpu.mean()
    pk_cross = lambda k: pk[pk.k == k].groupby("gpu").value.mean().mean() * 100
    return [
        ("Abstract/Sec V-B: expected energy reduction, k=1 (cross-device)", 29.1, cross("lassiee", 1)),
        ("Abstract/Sec V-B: expected energy reduction, k=3 (cross-device)", 48.2, cross("lassiee", 3)),
        ("Sec V-B: expected energy reduction, k=5 (cross-device)", 54.6, cross("lassiee", 5)),
        ("Sec V-B: vanilla LLM expected energy reduction, k=1", 10.5, cross("base_v1", 1)),
        ("Sec V-B: vanilla LLM expected energy reduction, k=3", 26.3, cross("base_v1", 3)),
        ("Sec V-B: vanilla LLM expected energy reduction, k=5", 34.6, cross("base_v1", 5)),
        ("Sec IV-A: pass@1 averaged over applications and devices", 81.4, pk_cross(1)),
        ("Sec IV-A: pass@3 averaged over applications and devices", 97.3, pk_cross(3)),
        ("Sec IV-A: pass@5 averaged over applications and devices", 99.0, pk_cross(5)),
        ("Sec IV-A: energy reduction, both platforms", 35.1, -both["energy_delta_pct"]),
        ("Sec IV-A: power reduction, both platforms", 7.2, -both["power_delta_pct"]),
        ("Sec IV-A: runtime reduction, both platforms", 27.9, -both["runtime_delta_pct"]),
        ("Sec IV-B: pairs reducing both energy and runtime (%)", 93.2, frac((e < 0) & (t < 0))),
        ("Sec IV-B: pairs reducing energy through power alone (%)", 6.8, frac((e < 0) & (t >= 0))),
        ("Sec IV-B: pairs below the diagonal, energy change < runtime change (%)", 72.7, frac(e < t)),
        ("Sec IV-B: pairs reducing power (%)", 70.4, frac(p < 0)),
        ("Sec IV-B: pairs reducing both power and runtime (%)", 63.6, frac((p < 0) & (t < 0))),
        ("Sec IV-B: pairs reducing power with a runtime increase (%)", 6.8, frac((p < 0) & (t > 0))),
        ("Sec IV-B: pairs trading higher power for speedup (%)", 29.5, frac((p > 0) & (t < 0))),
    ]


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--verbose", action="store_true", help="print every comparison")
    ap.add_argument("--show-close", action="store_true", help="also print CLOSE comparisons")
    ap.add_argument("--out", help="write the full comparison table to this CSV file")
    args = ap.parse_args()

    trials = load_trials()
    print(f"Loaded {len(trials)} application/GPU pairs, "
          f"{sum(len(d) for d in trials.values())} trials from paper_data/per_trial/")

    rep = Report()

    # ---- Table IV (all Table II rows are a subset of Table IV) -------------
    paper_t4 = pd.read_csv(os.path.join(DATA, "paper_values", "table4_performance.csv"))
    recs = []
    for (app, gpu), df in trials.items():
        row = table4_row(df)
        recs.append(dict(app=app, gpu=gpu, **{k: v for k, v in row.items() if not isinstance(v, list)}))
        prow = paper_t4[(paper_t4.app == PAPER_NAME.get(app, app)) & (paper_t4.gpu == gpu)]
        if prow.empty:
            print(f"WARNING: no Table IV row for {app}/{gpu}")
            continue
        prow = prow.iloc[0]
        for metric, val in row.items():
            rep.add("Table IV", app, gpu, metric, val, float(prow[metric]), CLOSE_TOL_TABLE4)
    t4 = pd.DataFrame(recs)

    paper_x = pd.read_csv(os.path.join(DATA, "paper_values", "table4_cross_app.csv"))
    best_iter = {k: min(table4_row(d)["best_trial_ee_iterations"]) for k, d in trials.items()}
    t4["best_trial_ee_iterations"] = [best_iter[(a, g)] for a, g in zip(t4.app, t4.gpu)]
    means = t4.groupby("gpu").mean(numeric_only=True)
    for _, prow in paper_x.iterrows():
        for metric in paper_x.columns[1:]:
            rep.add("Table II/IV cross-app avg", "all 22", prow.gpu, metric,
                    float(means.loc[prow.gpu, metric]), float(prow[metric]), CLOSE_TOL_TABLE4)

    # ---- Table V (all Table III rows are a subset of Table V) --------------
    erk_rows, pk_rows = [], []
    for (app, gpu), df in trials.items():
        n = len(df)
        for stage in ("base_v1", "lassiee"):
            c = int((df[f"{stage}_valid"] == "VALID").sum())
            for k in K_VALUES:
                erk_rows.append(dict(app=app, gpu=gpu, stage=stage, k=k,
                                     value=expected_energy_reduction_at_k(df, stage, k)))
                if stage == "lassiee":
                    pk_rows.append(dict(app=app, gpu=gpu, k=k, value=pass_at_k(n, c, k)))
    erk, pk = pd.DataFrame(erk_rows), pd.DataFrame(pk_rows)

    paper_t5 = pd.read_csv(os.path.join(DATA, "paper_values", "table5_energy_reduction_at_k.csv"))
    piv = erk.pivot_table(index=["app", "gpu", "k"], columns="stage", values="value")
    for _, prow in paper_t5.iterrows():
        for k in K_VALUES:
            if prow.app == "cross-app average":
                sub = piv.xs((prow.gpu, k), level=("gpu", "k"))
                lassi, vanilla = sub["lassiee"].mean(), sub["base_v1"].mean()
                app, tol = "all 22", CLOSE_TOL_CLAIM
                dtol = tol
            else:
                app = {v: k_ for k_, v in PAPER_NAME.items()}.get(prow.app, prow.app)
                lassi, vanilla = piv.loc[(app, prow.gpu, k), ["lassiee", "base_v1"]]
                tol = CLOSE_TOL_TABLE4 if k == 1 else CLOSE_TOL_ERK
                dtol = CLOSE_TOL_TABLE4 if k == 1 else CLOSE_TOL_ERK_DELTA
            rep.add("Table V", app, prow.gpu, f"LASSI-EE e-r@{k} (%)", 100 * lassi, float(prow[f"k{k}"]), tol)
            rep.add("Table V", app, prow.gpu, f"delta vs vanilla @{k} (pp)",
                    100 * (lassi - vanilla), float(prow[f"d{k}"]), dtol)

    # ---- Text claims --------------------------------------------------------
    for desc, paper, val in text_claims(t4, erk, pk):
        rep.add("Text", "", "", desc, val, paper, CLOSE_TOL_CLAIM)

    # ---- Output -------------------------------------------------------------
    res = rep.frame()
    if args.out:
        res.to_csv(args.out, index=False)
        print(f"Full comparison written to {args.out}")
    hidden = {"MATCH"} if args.show_close else {"MATCH", "CLOSE"}
    show = res if args.verbose else res[~res.status.isin(hidden)]
    if len(show):
        with pd.option_context("display.width", 200, "display.max_rows", None,
                               "display.max_colwidth", 70):
            print()
            print(show[["element", "app", "gpu", "metric", "paper", "computed", "abs_diff", "status", "note"]]
                  .to_string(index=False))
    print()
    close = res[res.status == "CLOSE"]
    if len(close) and not (args.verbose or args.show_close):
        print("CLOSE values by element (use --show-close to list them):",
              ", ".join(f"{e} {n}" for e, n in close.element.value_counts().items()))
    print("Summary:", ", ".join(f"{s} {n}" for s, n in res.status.value_counts().items()),
          f"(of {len(res)} values)")
    print("MATCH = equal within printed rounding; CLOSE = small difference (e.g. Monte Carlo noise in "
          "the paper's k=3/5 values);\nKNOWN = documented in paper_data/README.md; DIFF = unexplained.")
    return 1 if (res.status == "DIFF").any() else 0


if __name__ == "__main__":
    sys.exit(main())
