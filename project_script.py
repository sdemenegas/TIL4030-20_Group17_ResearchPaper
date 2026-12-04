import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import re
import pdfplumber

services = pd.read_csv("data/services/services-2025-12.csv.gz")
disruptions = pd.read_csv("data/disruptions/disruptions-2025.csv")

# Station mapping
station_map = {}

for _, row in disruptions.dropna(
    subset=["rdt_station_codes", "rdt_station_names"]
).iterrows():
  codes = [c.strip() for c in str(row["rdt_station_codes"]).split(",")]
  names = [n.strip() for n in str(row["rdt_station_names"]).split(",")]
  if len(codes) == len(names):
    for code, name in zip(codes, names):
      if code and name and code not in station_map:
        station_map[code] = name

# Unnecessary columns
unwanted = ['rdt_id', 'ns_lines', 'rdt_lines', 'rdt_lines_id', 'rdt_station_names', 'cause_nl', 'cause_en', 'statistical_cause_nl']
disruptions = disruptions.drop(unwanted, axis=1)

# Initial test for December 2025
disruptions["start_dt"] = pd.to_datetime(disruptions["start_time"], errors="coerce")
disruptions = disruptions[(disruptions["start_dt"] >= "2025-12-01") & (disruptions["start_dt"] < "2026-01-01")].copy()

# Delete external disturbances and duration_minutes == 0
disruptions = disruptions[
    (disruptions["cause_group"].fillna("").str.strip().str.lower() != "external")
    & (disruptions["duration_minutes"].notna())
    & (disruptions["duration_minutes"] != 0)
].copy()
print(disruptions.head())




# 1. By disruption type
by_dis_type = disruptions.groupby("statistical_cause_en", dropna=False)["duration_minutes"].agg(
    count="count",
    total_min="sum",
    mean_min="mean",
    median_min="median",
    max_min="max",
).sort_values("count", ascending=False)

print(by_dis_type.round(1))


# 4. By railway station (explode rdt_station_codes)
by_station_df = disruptions.copy()
by_station_df["station_code"] = (
    by_station_df["rdt_station_codes"].fillna("").str.split(",")
)
by_station_df = by_station_df.explode("station_code")
by_station_df["station_code"] = by_station_df["station_code"].str.strip()
by_station_df = by_station_df[by_station_df["station_code"] != ""]
by_station_df["station_name"] = (
    by_station_df["station_code"].map(station_map).fillna(by_station_df["station_code"])
)

by_station = (
    by_station_df.groupby(["station_code", "station_name"], dropna=False)[
        "duration_minutes"
    ]
    .agg(
        count="count",
        total_min="sum",
        mean_min="mean",
        median_min="median",
    )
    .sort_values("count", ascending=False)
    .reset_index()
)

by_station_cause = (
    by_station_df.groupby(
        ["station_code", "station_name", "statistical_cause_en"], dropna=False
    )["duration_minutes"]
    .agg(
        count="count",
        total_min="sum",
        mean_min="mean",
        median_min="median",
    )
    .sort_values("total_min", ascending=False)
    .reset_index()
)

print("\n--- Top 10 stations by frequency ---")
print(by_station.head(10).round(1))

print("\n--- Top 10 (station, statistical_cause_en) by total duration ---")
print(by_station_cause.head(10).round(1))

output_dir = Path("output")
output_dir.mkdir(parents=True, exist_ok=True)

def save_and_show(filename: str, dpi: int = 300):
  out_path = output_dir / filename
  plt.tight_layout()
  plt.savefig(out_path, dpi=dpi, bbox_inches="tight")
  plt.show()
  print("Saved:", out_path.resolve())

# --- Bar chart 1: Top 10 Stations with the most disruptions - Dec 2025 ---
top10_stations = by_station.head(10)
plt.figure(figsize=(10, 6))
sns.barplot(data=top10_stations, x="count", y="station_name")
plt.title("Top 10 Most Frequently Affected Stations — Dec 2025")
plt.xlabel("Count")
plt.ylabel("Station Name")
save_and_show("01_top10_stations_count.png")

# --- Bar chart 2: Top 10 most frequent disruption types - Dec 2025 ---
top10_dis_type = by_dis_type.head(10).reset_index()
plt.figure(figsize=(10, 6))
sns.barplot(data=top10_dis_type, x="count", y="statistical_cause_en")
plt.title("Top 10 Disruption Types (statistical_cause_en) — Dec 2025")
plt.xlabel("Count")
plt.ylabel("Disruption Type")
save_and_show("02_top10_distypes_count.png")

# --- Bar chart 3: Top 10 stations by total duration of disruptions (total_min) ---
top10_dur_stations = by_station.sort_values("total_min", ascending=False).head(10)

plt.figure(figsize=(10, 6))
sns.barplot(data=top10_dur_stations, x="total_min", y="station_name")
plt.title("Top 10 Stations by Total Disruption Duration (min) — Dec 2025")
plt.xlabel("Total Duration (minutes)")
plt.ylabel("Station Name")
save_and_show("03_top10_stations_totalduration.png")

# --- Bar chart 4: Top 10 disruption types by total duration ---
top10_dur_types = (
    by_dis_type.sort_values("total_min", ascending=False).head(10).reset_index()
)

plt.figure(figsize=(10, 6))
sns.barplot(data=top10_dur_types, x="total_min", y="statistical_cause_en")
plt.title("Top 10 Disruption Types by Total Duration (min) — Dec 2025")
plt.xlabel("Total Duration (minutes)")
plt.ylabel("Disruption Type")
save_and_show("04_top10_distypes_totalduration.png")


# Οutlier check (IQR method) for duration ---
q1 = disruptions["duration_minutes"].quantile(0.25)
q3 = disruptions["duration_minutes"].quantile(0.75)
iqr = q3 - q1
upper_fence = q3 + 1.5 * iqr

outliers_high = disruptions[disruptions["duration_minutes"] > upper_fence].sort_values(
    "duration_minutes", ascending=False
)

print(f"Q1: {q1:.1f}, Q3: {q3:.1f}, IQR: {iqr:.1f}, Upper fence (Q3 + 1.5*IQR): {upper_fence:.1f}")
print(f"High outliers count: {len(outliers_high)} out of {len(disruptions)}")
print(
    outliers_high[
        ["start_time", "duration_minutes", "cause_group", "statistical_cause_en", "rdt_station_codes"]
    ].head(10)
)

# --- 5. Boxplot: Duration distribution and outliers by cause_group
group_order = (
    disruptions.groupby("cause_group")["duration_minutes"]
    .median()
    .sort_values(ascending=False)
    .index
)

plt.figure(figsize=(10, 6))
sns.boxplot(data=disruptions, x="duration_minutes", y="cause_group", order=group_order)
plt.title("Duration Distribution & Outliers by Cause Group — Dec 2025")
plt.xlabel("Duration (minutes)")
plt.ylabel("Cause Group")
save_and_show("05_boxplot_disgroup_duration.png")

# --- 6. Boxplot (log scale): Duration distribution and outliers by cause_group
plt.figure(figsize=(10, 6))
sns.boxplot(data=disruptions, x="duration_minutes", y="cause_group", order=group_order)
plt.xscale("log")
plt.title("Duration Distribution (Log Scale) by Cause Group — Dec 2025")
plt.xlabel("Duration (minutes, log scale)")
plt.ylabel("Cause Group")
save_and_show("06_boxplot_disgroup_duration_log.png")

# --- 7. Boxplot for the Top 8 most frequent statistical_cause_en ---
top8_causes = (
    disruptions["statistical_cause_en"].value_counts().head(8).index
)
sub_causes = disruptions[disruptions["statistical_cause_en"].isin(top8_causes)]

plt.figure(figsize=(10, 6))
sns.boxplot(
    data=sub_causes,
    x="duration_minutes",
    y="statistical_cause_en",
    order=top8_causes,
)
plt.title("Duration Distribution & Outliers (Top 8 Causes) — Dec 2025")
plt.xlabel("Duration (minutes)")
plt.ylabel("Statistical Cause")
save_and_show("07_boxplot_top8_distypes.png")


# services
SRC = "data/services/services-2025-12.csv.gz"
OUT = "data/services/services-2025-12-clean.csv"

df = pd.read_csv(SRC)
print("Columns:", list(df.columns))
print("Rows before:", len(df))

# delete columns 
df = df.drop(columns=[
    "Service:RDT-ID",
    "Service:Type",
    "Service:Completely cancelled",
    "Service:Partly cancelled",
    "Stop:Station name",
    "Stop:Arrival time",
    "Stop:Departure time",
    "Stop:Platform change",
    "Stop:Planned platform",
    "Stop:Actual platform",
    ])

arr = df["Stop:Arrival delay"].fillna(0)
dep = df["Stop:Departure delay"].fillna(0)
df = df[~((arr == 0) & (dep == 0))]

print("Rows after:", len(df))
df.to_csv(OUT, index=False)
print("Saved to", OUT)

# Station type

pdf_path = Path("data/stations/Stationsnamen-met-stationsklasse-obv-NV2026-bijlage-25.pdf")
VALID_CLASSES = {"kathedraal", "mega", "plus", "basis", "halte"}
CLASS_RE = re.compile(
    r"\b(kathedraal|mega|plus|basis|halte)\b", flags=re.IGNORECASE
)

SKIP_PREFIXES = (
    "stations (paragraaf",
    "onderstaande tabel",
    "de bepaling van",
    "b h de onderstaande",
    "naam van het station",
    "bijlage 25",
    "netverklaring",
    "blad ",
)

pdf_station_class_by_name = {}

with pdfplumber.open(pdf_path) as pdf:
  for page in pdf.pages:
    text = page.extract_text() or ""
    for raw_line in text.splitlines():
      line = re.sub(r"\s+", " ", raw_line).strip()
      if not line or line.lower().startswith(SKIP_PREFIXES):
        continue

      matches = list(CLASS_RE.finditer(line))
      if not matches:
        continue

      start_idx = 0
      for m in matches:
        name_chunk = line[start_idx : m.start()].strip(" -|:\t")
        cls_val = m.group(1).lower()
        if name_chunk and cls_val in VALID_CLASSES:
          clean_name = re.sub(r"\s+", " ", name_chunk).strip().lower()
          pdf_station_class_by_name[clean_name] = cls_val
        start_idx = m.end()

print(
    f"Extracted {len(pdf_station_class_by_name)} station-class entries from PDF"
)
print("Sample entries:", list(pdf_station_class_by_name.items())[:8])

# Map station_code -> stationsklasse using existing `station_map`
manual_name_fixes = {
    "'s-hertogenbosch": "hertogenbosch ( -)",
    "'s-hertogenbosch oost": "hertogenbosch oost -)",
}

station_class_map = {}
unmatched = []

for code, name in station_map.items():
  norm_name = re.sub(r"\s+", " ", str(name)).strip().lower()
  if norm_name in pdf_station_class_by_name:
    station_class_map[code] = pdf_station_class_by_name[norm_name]
  elif (
      norm_name in manual_name_fixes
      and manual_name_fixes[norm_name] in pdf_station_class_by_name
  ):
    station_class_map[code] = pdf_station_class_by_name[
        manual_name_fixes[norm_name]
    ]
  else:
    unmatched.append((code, name))

print(
    f"Mapped {len(station_class_map)} / {len(station_map)} station codes in"
    " `station_class_map`"
)
print("Unmatched station_map entries:", unmatched)

# Build or update `by_station_df` with `stationsklasse`
if "by_station_df" not in globals() or not isinstance(
    by_station_df, pd.DataFrame
):
  by_station_df = (
      disruptions.assign(
          station_code=disruptions["rdt_station_codes"]
          .fillna("")
          .str.split(",")
      )
      .explode("station_code")
      .assign(station_code=lambda d: d["station_code"].str.strip())
      .query("station_code != ''")
      .copy()
  )

by_station_df["stationsklasse"] = (
    by_station_df["station_code"].map(station_class_map).fillna("unknown")
)

print("\n--- Dec 2025 station-event rows by stationsklasse ---")
print(by_station_df["stationsklasse"].value_counts(dropna=False))

class_order = ["kathedraal", "mega", "plus", "basis", "halte", "unknown"]

by_class = (
    by_station_df.groupby("stationsklasse", dropna=False)["duration_minutes"]
    .agg(
        station_event_rows="count",
        unique_stations="nunique",
        total_min="sum",
        median_min="median",
        mean_min="mean",
    )
    .reindex([c for c in class_order if c in by_station_df["stationsklasse"].unique()])
    .reset_index()
)

print(by_class.round(1))

# --- Barchart 8: Station-event count by stationsklasse (Dec 2025) ---
plt.figure(figsize=(9, 5))
sns.barplot(data=by_class, x="station_event_rows", y="stationsklasse", order=by_class["stationsklasse"])
plt.title("Disruption Station-Event Mentions by Station Class — Dec 2025")
plt.xlabel("Count of Station-Disruption Mentions")
plt.ylabel("Station Class (stationsklasse)")
save_and_show("08_stationtypes_count.png")

# --- Barchart 9: Total disruption duration (minutes) by stationsklasse ---
plt.figure(figsize=(9, 5))
sns.barplot(data=by_class, x="total_min", y="stationsklasse", order=by_class["stationsklasse"])
plt.title("Total Disruption Duration (min) by Station Class — Dec 2025")
plt.xlabel("Total Duration (minutes)")
plt.ylabel("Station Class (stationsklasse)")
save_and_show("09_stationtypes_totalduration.png")

# --- Barchart 10: Heatmap of total duration (min) across Station Class x Cause Group ---
pivot_count = (
    by_station_df.pivot_table(
        index="stationsklasse",
        columns="cause_group",
        values="duration_minutes",
        aggfunc="count",
        fill_value=0,
    )
    .reindex([c for c in class_order if c in by_station_df["stationsklasse"].unique()])
)

plt.figure(figsize=(10, 5.5))
sns.heatmap(pivot_count, annot=True, fmt=".0f", cmap="YlOrRd")
plt.title("Disruption Station-Event Count: Station Type × Cause Group — Dec 2025")
plt.xlabel("Cause Group")
plt.ylabel("Station Type (stationsklasse)")
save_and_show("10_stationtypes_distypes_heatmap.png")

# --- 11. Positive train delay distributions (linear scale, 0-30 min) ---
arr_pos = df["Stop:Arrival delay"].dropna()
arr_pos = arr_pos[arr_pos > 0]

dep_pos = df["Stop:Departure delay"].dropna()
dep_pos = dep_pos[dep_pos > 0]

plt.figure(figsize=(10, 5.5))
sns.kdeplot(arr_pos, label="Arrival delay (> 0 min)", fill=True, alpha=0.35)
sns.kdeplot(dep_pos, label="Departure delay (> 0 min)", fill=True, alpha=0.35)
plt.xlim(0, 30)
plt.title(
    "Positive Train Delay Distributions (Linear Scale, 0–30 min) — Dec 2025"
)
plt.xlabel("Delay (minutes)")
plt.ylabel("Density")
plt.legend()
save_and_show("11_delay_distribution_linear.png")

station_col = (
    "Stop:RDT station code"
    if "Stop:RDT station code" in df.columns
    else "Stop:Station code"
)

arr_class_df = df[df["Stop:Arrival delay"] > 0].copy()
arr_class_df["stationsklasse"] = (
    arr_class_df[station_col].map(station_class_map).fillna("unknown")
)

by_delay_class = (
    arr_class_df.groupby("stationsklasse", dropna=False)["Stop:Arrival delay"]
    .agg(delay_count="count", total_delay_min="sum")
    .reindex([c for c in class_order if c in arr_class_df["stationsklasse"].unique()])
    .reset_index()
)

print(by_delay_class)

# --- 12. Arrival delay count by station class ---
plt.figure(figsize=(9, 5.5))
sns.barplot(
    data=by_delay_class,
    x="delay_count",
    y="stationsklasse",
    order=by_delay_class["stationsklasse"],
)
plt.title("Arrival Delay Count by Station Class — Dec 2025")
plt.xlabel("Number of Delayed Stops")
plt.ylabel("Station Class (stationsklasse)")
save_and_show("12_arrival_delay_count_by_stationsklasse.png")

# --- 13. Total arrival delay minutes by station class ---
plt.figure(figsize=(9, 5.5))
sns.barplot(
    data=by_delay_class,
    x="total_delay_min",
    y="stationsklasse",
    order=by_delay_class["stationsklasse"],
)
plt.title("Total Arrival Delay Duration by Station Class — Dec 2025")
plt.xlabel("Total Arrival Delay (minutes)")
plt.ylabel("Station Class (stationsklasse)")
save_and_show("13_arrival_delay_total_by_stationsklasse.png")