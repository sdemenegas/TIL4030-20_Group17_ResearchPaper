import pandas as pd
df = pd.read_csv("data/linked/linked_2025-12-01_2026-01-01_dep_or_arr_w30.csv")

print(df.groupby("stationsklasse")[["mean_delay", "base_delay", "base_cancel_rate"]]
        .mean().round(2))