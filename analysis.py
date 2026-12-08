"""
Analysis: disruption characteristics, station class -> delays and cancellations
Input: the linked file from data_link.py (one row per disruption x station)
"""

from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from patsy import dmatrix

LINKED = "data/linked/linked_2025-12-01_2026-01-01_dep_or_arr_w30.csv"
SENSITIVITY_FILES = {   # other linked files to compare (run data_link.py with these settings first)
    "window_0": "data/linked/linked_2025-12-01_2026-01-01_dep_or_arr_w0.csv",
    "window_60": "data/linked/linked_2025-12-01_2026-01-01_dep_or_arr_w60.csv",
    "arr_or_dep": "data/linked/linked_2025-12-01_2026-01-01_arr_or_dep_w30.csv",
}
OUT = Path("output/analysis")

CAUSE = "cause_group"           # or "statistical_cause_en"
MIN_ROWS_PER_CAUSE = 30         # rarer causes -> "other"
MERGE_CLASSES = {"kathedraal": "kathedraal/mega", "mega": "kathedraal/mega"}
CLASS_ORDER = ["kathedraal/mega", "plus", "basis", "halte"]
REF_CLASS = "halte"
INTERACTION = True              # cause x station class
USE_BASELINE = True             # control for the station's normal level

# 1. Prepare
def prepare(path):
    df = pd.read_csv(path, parse_dates=["start_time"], keep_default_na=False, na_values=[""])
    df["klasse"] = df["stationsklasse"].replace(MERGE_CLASSES)
    counts = df[CAUSE].value_counts()
    df["cause"] = df[CAUSE].where(df[CAUSE].isin(counts[counts >= MIN_ROWS_PER_CAUSE].index), "other")

    df["n_ran"] = df["n_stops"] - df["n_cancelled"]
    df["log_delay"] = np.log1p(df["mean_delay"])
    df["log_duration"] = np.log(df["duration_minutes"])
    df["peak"] = (df["start_time"].dt.hour.isin([7, 8, 16, 17, 18])
                  & (df["start_time"].dt.day_of_week < 5)).astype(int)
    df["weekend"] = (df["start_time"].dt.day_of_week >= 5).astype(int)
    for c in ["base_delay", "base_cancel_rate"]:
        df[c] = df[c].fillna(df[c].median())
    return df


def rhs(df, interaction=INTERACTION, duration=True):
    ref_cause = df["cause"].value_counts().index[0]
    op = " * " if interaction else " + "
    x = f"C(cause, Treatment('{ref_cause}')){op}C(klasse, Treatment('{REF_CLASS}')) + peak + weekend"
    return x + (" + log_duration" if duration else "")


def clustered(d):
    return {"cov_type": "cluster", "cov_kwds": {"groups": pd.factorize(d["rdt_id"])[0]}}


def wald_interaction(m):
    names = [n for n in m.params.index if ":" in n]
    if not names:
        return np.nan
    return float(m.wald_test(", ".join(f"{n} = 0" for n in names), scalar=True).pvalue)

# 2. Models
def ols_delay(d, x):
    """M1: log mean delay, OLS, SE clustered by disruption."""
    d = d.dropna(subset=["mean_delay"])
    base = " + base_delay" if USE_BASELINE else ""
    return smf.ols(f"log_delay ~ {x}{base}", data=d).fit(**clustered(d))


def logit_counts(d, x, success, trials, base_col):
    """Binomial logit on 'success out of trials' (M2 cancellations, M3 delayed >= 3 min)."""
    d = d[d[trials] > 0]
    base = f" + {base_col}" if (USE_BASELINE and base_col) else ""
    X = dmatrix(f"{x}{base}", d, return_type="dataframe")
    y = np.column_stack([d[success], d[trials] - d[success]])
    return sm.GLM(y, X, family=sm.families.Binomial()).fit(**clustered(d))


def negbin_delay(d, x):
    """M4: total delay minutes per scheduled stop, negative binomial."""
    d = d.dropna(subset=["mean_delay"])
    base = " + base_delay" if USE_BASELINE else ""
    return smf.glm(f"total_delay ~ {x}{base}", data=d, family=sm.families.NegativeBinomial(alpha=1.0),
                   offset=np.log(d["n_stops"])).fit(**clustered(d))


def mixed_delay(d, x):
    """M5: log mean delay, random intercept per station."""
    d = d.dropna(subset=["mean_delay"])
    base = " + base_delay" if USE_BASELINE else ""
    return smf.mixedlm(f"log_delay ~ {x}{base}", data=d, groups=d["station_code"]).fit()


def table(models):
    """Coefficients + p-values side by side; exp(coef) for logit/NB models."""
    cols = []
    for name, (m, expo) in models.items():
        coef = np.exp(m.params) if expo else m.params
        cols.append(pd.DataFrame({f"{name}": coef, f"{name}_p": m.pvalues}))
    return pd.concat(cols, axis=1).round(3)

# 3. Run
def run(path=LINKED):
    OUT.mkdir(parents=True, exist_ok=True)
    df = prepare(path)

    # Descriptives
    print(f"Rows: {len(df)} | disruptions: {df['rdt_id'].nunique()} | stations: {df['station_code'].nunique()}")
    desc = df.groupby("klasse").agg(
        rows=("rdt_id", "size"), stations=("station_code", "nunique"),
        trains=("n_stops", "sum"), mean_delay=("mean_delay", "mean"), base_delay=("base_delay", "mean"),
        cancelled=("n_cancelled", "sum"), delayed_3min=("n_delayed", "sum")).reindex(CLASS_ORDER)
    desc["cancel_share"] = desc["cancelled"] / desc["trains"]
    desc["delayed_share"] = desc["delayed_3min"] / (desc["trains"] - desc["cancelled"])
    print("\n=== By station class ===\n", desc.round(3).to_string())
    print("\n=== Rows per cause ===\n", df["cause"].value_counts().to_string())
    print("\n=== Rows per cause x class ===\n",
          pd.crosstab(df["cause"], df["klasse"])[[c for c in CLASS_ORDER if c in df["klasse"].unique()]].to_string())
    desc.to_csv(OUT / "descriptives_by_class.csv")

    x = rhs(df)
    # Main models
    m1 = ols_delay(df, x)                                                    # M1: delays
    m2 = logit_counts(df, x, "n_cancelled", "n_stops", "base_cancel_rate")  # M2: cancellations
    m3 = logit_counts(df, x, "n_delayed", "n_ran", None)                    # M3: delayed >= 3 min
    print("\n=== M1: log mean delay (OLS) ===\n", m1.summary())
    print(f"\nInteraction Wald p:  delay {wald_interaction(m1):.3f} | "
          f"cancellations {wald_interaction(m2):.3f} | delayed>=3min {wald_interaction(m3):.3f}")

    # Robustness
    m4 = negbin_delay(df, x)                                                 # M4: negative binomial
    m5 = mixed_delay(df, x)                                                  # M5: mixed model
    r_nodur = ols_delay(df, rhs(df, duration=False))
    r_trim = ols_delay(df[df["duration_minutes"] <= 1440], x)

    res = table({"M1_logdelay": (m1, False), "M2_cancel_OR": (m2, True), "M3_delayed_OR": (m3, True),
                 "M4_NB_rate": (m4, True), "M5_mixed": (m5, False),
                 "R_no_duration": (r_nodur, False), "R_trim24h": (r_trim, False)})
    print("\n=== All models (OR / rate ratios exponentiated) ===\n", res.to_string())
    res.to_csv(OUT / "regression_results.csv")

    # Sensitivity: station-class effects (no interaction) across linking settings
    rows = []
    for label, f in {"main": path, **SENSITIVITY_FILES}.items():
        if not Path(f).exists():
            print(f"(skipping sensitivity '{label}': {f} not found)")
            continue
        d = prepare(f)
        xs = rhs(d, interaction=False)
        a, b = ols_delay(d, xs), logit_counts(d, xs, "n_cancelled", "n_stops", "base_cancel_rate")
        for k in a.params.index:
            if "klasse" in k:
                rows.append({"setting": label, "class": k.split("[T.")[-1].rstrip("]"),
                             "delay_coef": a.params[k], "delay_p": a.pvalues[k],
                             "cancel_OR": np.exp(b.params[k]), "cancel_p": b.pvalues[k]})
    sens = pd.DataFrame(rows).round(3)
    print("\n=== Sensitivity: station class vs halte ===\n", sens.to_string(index=False))
    sens.to_csv(OUT / "sensitivity.csv", index=False)
    print("\nSaved to", OUT)


if __name__ == "__main__":
    run()