import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import re
import pdfplumber

# --- 1. Setup & helper functions ---
output_dir = Path("output")
output_dir.mkdir(parents=True, exist_ok=True)


def save_and_show(filename: str, dpi: int = 300):
  out_path = output_dir / filename
  plt.tight_layout()
  plt.savefig(out_path, dpi=dpi, bbox_inches="tight")
  plt.show()
  print("Saved:", out_path.resolve())

# --- 2. Load & clean disruptions (Dec 2025) ---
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

disruptions["start_dt"] = pd.to_datetime(disruptions["start_time"], errors="coerce")
disruptions = disruptions[(disruptions["start_dt"] >= "2025-12-01") & (disruptions["start_dt"] < "2026-01-01")].copy()

# Delete external disturbances and duration_minutes == 0
disruptions = disruptions[
    (disruptions["cause_group"].fillna("").str.strip().str.lower() != "external")
    & (disruptions["duration_minutes"].notna())
    & (disruptions["duration_minutes"] != 0)
].copy()

print("Cleaned disruptions rows:", len(disruptions))


by_dis_type = disruptions.groupby("statistical_cause_en", dropna=False)["duration_minutes"].agg(
    count="count",
    total_min="sum",
    mean_min="mean",
    median_min="median",
    max_min="max",
).sort_values("count", ascending=False)
print("\n--- By disruption type ---")
print(by_dis_type.round(1))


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
print("\n--- Top 10 stations by frequency ---")
print(by_station.head(10).round(1))

# --- 3. Disruption overview & duration plots (01 - 07) ---
plt.figure(figsize=(8, 5))
sns.barplot(data=by_station.head(10), x="count", y="station_name")
plt.title("Top 10 Most Frequently Affected Stations — Dec 2025")
plt.xlabel("Count")
plt.ylabel("Station Name")
save_and_show("01_top10_stations_count.png")

plt.figure(figsize=(8, 5))
sns.barplot(
    data=by_dis_type.head(10).reset_index(), x="count", y="statistical_cause_en"
)
plt.title("Top 10 Disruption Types (statistical_cause_en) — Dec 2025")
plt.xlabel("Count")
plt.ylabel("Disruption Type")
save_and_show("02_top10_distypes_count.png")

plt.figure(figsize=(8, 5))
sns.barplot(
    data=by_station.sort_values("total_min", ascending=False).head(10),
    x="total_min",
    y="station_name",
)
plt.title("Top 10 Stations by Total Disruption Duration (min) — Dec 2025")
plt.xlabel("Total Duration (minutes)")
plt.ylabel("Station Name")
save_and_show("03_top10_stations_totalduration.png")

plt.figure(figsize=(8, 5))
sns.barplot(
    data=by_dis_type.sort_values("total_min", ascending=False)
    .head(10)
    .reset_index(),
    x="total_min",
    y="statistical_cause_en",
)
plt.title("Top 10 Disruption Types by Total Duration (min) — Dec 2025")
plt.xlabel("Total Duration (minutes)")
plt.ylabel("Disruption Type")
save_and_show("04_top10_distypes_totalduration.png")

# Outlier check (IQR method) for disruption duration
q1 = disruptions["duration_minutes"].quantile(0.25)
q3 = disruptions["duration_minutes"].quantile(0.75)
iqr = q3 - q1
upper_fence = q3 + 1.5 * iqr
outliers_high = disruptions[
    disruptions["duration_minutes"] > upper_fence
].sort_values("duration_minutes", ascending=False)
print(
    f"\nIQR={iqr:.1f}, Upper fence={upper_fence:.1f}, High"
    f" outliers={len(outliers_high)}/{len(disruptions)}"
)

group_order = (
    disruptions.groupby("cause_group")["duration_minutes"]
    .median()
    .sort_values(ascending=False)
    .index
)

plt.figure(figsize=(8, 5))
sns.boxplot(
    data=disruptions, x="duration_minutes", y="cause_group", order=group_order
)
plt.title("Duration Distribution & Outliers by Cause Group — Dec 2025")
plt.xlabel("Duration (minutes)")
plt.ylabel("Cause Group")
save_and_show("05_boxplot_disgroup_duration.png")

plt.figure(figsize=(8, 5))
sns.boxplot(
    data=disruptions, x="duration_minutes", y="cause_group", order=group_order
)
plt.xscale("log")
plt.title("Duration Distribution (Log Scale) by Cause Group — Dec 2025")
plt.xlabel("Duration (minutes, log scale)")
plt.ylabel("Cause Group")
save_and_show("06_boxplot_disgroup_duration_log.png")

top8_causes = disruptions["statistical_cause_en"].value_counts().head(8).index
sub_causes = disruptions[disruptions["statistical_cause_en"].isin(top8_causes)]

plt.figure(figsize=(8, 5))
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

# --- 4. Load & clean services + extract ProRail station classes ---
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


# Exclude 'unknown' stations (e.g. cross-border/unmapped stations)
known_class_order = ["kathedraal", "mega", "plus", "basis", "halte"]
station_col = (
    "Stop:RDT station code"
    if "Stop:RDT station code" in df.columns
    else "Stop:Station code"
)

all_station_codes = pd.Index(
    df[station_col].dropna().astype(str).str.strip().unique()
).union(pd.Index(station_map.keys()))

stations_per_class_df = pd.DataFrame({"station_code": all_station_codes})
stations_per_class_df["stationsklasse"] = (
    stations_per_class_df["station_code"].map(station_class_map).fillna("unknown")
)
stations_per_class_df = stations_per_class_df[
    stations_per_class_df["stationsklasse"].isin(known_class_order)
]

present_known_classes = [
    c
    for c in known_class_order
    if c in stations_per_class_df["stationsklasse"].unique()
]

stations_per_class = (
    stations_per_class_df.groupby("stationsklasse", dropna=False)["station_code"]
    .nunique()
    .reindex(present_known_classes)
    .reset_index(name="station_count")
)

by_station_df["stationsklasse"] = (
    by_station_df["station_code"].map(station_class_map).fillna("unknown")
)
known_station_df = by_station_df[
    by_station_df["stationsklasse"].isin(present_known_classes)
].copy()

by_class_norm = (
    known_station_df.groupby("stationsklasse", dropna=False)["duration_minutes"]
    .agg(station_event_rows="count", total_min="sum")
    .reindex(present_known_classes)
    .reset_index()
    .merge(stations_per_class, on="stationsklasse", how="left")
)
by_class_norm["events_per_station"] = (
    by_class_norm["station_event_rows"] / by_class_norm["station_count"]
)
by_class_norm["duration_per_station"] = (
    by_class_norm["total_min"] / by_class_norm["station_count"]
)

arr_class_df = df[df["Stop:Arrival delay"] > 0].copy()
arr_class_df["stationsklasse"] = (
    arr_class_df[station_col].map(station_class_map).fillna("unknown")
)
arr_class_df = arr_class_df[
    arr_class_df["stationsklasse"].isin(present_known_classes)
]

by_delay_norm = (
    arr_class_df.groupby("stationsklasse", dropna=False)["Stop:Arrival delay"]
    .agg(delay_count="count", total_delay_min="sum")
    .reindex(present_known_classes)
    .reset_index()
    .merge(stations_per_class, on="stationsklasse", how="left")
)
by_delay_norm["delays_per_station"] = (
    by_delay_norm["delay_count"] / by_delay_norm["station_count"]
)
by_delay_norm["delay_min_per_station"] = (
    by_delay_norm["total_delay_min"] / by_delay_norm["station_count"]
)



# --- 5. Station class & arrival delay plots (08 - 13) ---
plt.figure(figsize=(8, 5))
sns.barplot(
    data=by_class_norm,
    x="events_per_station",
    y="stationsklasse",
    order=present_known_classes,
)
plt.title("Average Disruption Mentions per Station by Station Class — Dec 2025")
plt.xlabel("Disruption Mentions per Station")
plt.ylabel("Station Class")
save_and_show("08_stationtypes_count_per_station.png")

plt.figure(figsize=(8, 5))
sns.barplot(
    data=by_class_norm,
    x="duration_per_station",
    y="stationsklasse",
    order=present_known_classes,
)
plt.title(
    "Average Disruption Duration (min) per Station by Station Class — Dec 2025"
)
plt.xlabel("Disruption Duration per Station (minutes)")
plt.ylabel("Station Class")
save_and_show("09_stationtypes_totalduration_per_station.png")

station_counts = stations_per_class.set_index("stationsklasse")["station_count"]

pivot_count = known_station_df.pivot_table(
    index="stationsklasse",
    columns="cause_group",
    values="duration_minutes",
    aggfunc="count",
    fill_value=0,
).reindex(present_known_classes)

pivot_mean_count = pivot_count.div(pivot_count.index.map(station_counts), axis=0)

plt.figure(figsize=(8, 5))
sns.heatmap(pivot_mean_count, annot=True, fmt=".2f", cmap="YlOrRd")
plt.title(
    "Avg. Disruption Station-Events per Station: Station Class × Cause Group —"
    " Dec 2025"
)
plt.xlabel("Cause Group")
plt.ylabel("Station Class")
save_and_show("10_stationtypes_distypes_heatmap.png")

arr_pos = df["Stop:Arrival delay"].dropna()
arr_pos = arr_pos[arr_pos > 0]
dep_pos = df["Stop:Departure delay"].dropna()
dep_pos = dep_pos[dep_pos > 0]

plt.figure(figsize=(8, 5))
sns.kdeplot(arr_pos, label="Arrival delay", fill=True, alpha=0.35)
sns.kdeplot(dep_pos, label="Departure delay", fill=True, alpha=0.35)
plt.xlim(0, 30)
plt.title("Train Delay Distributions (Linear Scale, 0–30 min) — Dec 2025")
plt.xlabel("Delay (minutes)")
plt.ylabel("Density")
plt.legend()
save_and_show("11_delay_distribution_linear.png")

plt.figure(figsize=(8, 5))
sns.barplot(
    data=by_delay_norm,
    x="delays_per_station",
    y="stationsklasse",
    order=present_known_classes,
)
plt.title("Average Delayed Arrivals per Station by Station Class — Dec 2025")
plt.xlabel("Delayed Arrivals per Station")
plt.ylabel("Station Class")
save_and_show("12_arrival_delay_count_per_station.png")

plt.figure(figsize=(8, 5))
sns.barplot(
    data=by_delay_norm,
    x="delay_min_per_station",
    y="stationsklasse",
    order=present_known_classes,
)
plt.title("Average Arrival Delay Minutes per Station by Station Class — Dec 2025")
plt.xlabel("Arrival Delay Minutes per Station")
plt.ylabel("Station Class")
save_and_show("13_arrival_delay_total_per_station.png")


# --- 6. Map of Dutch stations: size by stationsklasse, color by disruption count ---
from matplotlib.lines import Line2D
import urllib.error
import urllib.request
import geopandas as gpd

TARGET_EPSG = 28992  # Change to 3857 for Web Mercator

class_size_map = {
    "kathedraal": 260,
    "mega": 185,
    "plus": 125,
    "basis": 75,
    "halte": 38,
}

stations_meta = pd.read_csv("data/stations/stations-2023-09.csv")

stations_coords = stations_meta[
    ["code", "name_long", "country", "geo_lat", "geo_lng"]
].copy()
stations_coords["station_code"] = (
    stations_coords["code"].astype(str).str.strip()
)
stations_coords["geo_lat"] = pd.to_numeric(
    stations_coords["geo_lat"], errors="coerce"
)
stations_coords["geo_lng"] = pd.to_numeric(
    stations_coords["geo_lng"], errors="coerce"
)

# Keep only Dutch stations with known ProRail station class and valid coordinates
stations_coords["stationsklasse"] = (
    stations_coords["station_code"].map(station_class_map).fillna("unknown")
)

kept_stations_map = stations_coords[
    (stations_coords["country"].astype(str).str.strip().str.upper() == "NL")
    & (stations_coords["stationsklasse"].isin(present_known_classes))
    & (stations_coords["geo_lat"].notna())
    & (stations_coords["geo_lng"].notna())
].drop_duplicates(subset=["station_code"])

# Count Dec 2025 disruption station-events per station
station_event_counts = (
    known_station_df.groupby("station_code", dropna=False)
    .size()
    .rename("event_count")
)

map_df = kept_stations_map.merge(
    station_event_counts, on="station_code", how="left"
)
map_df["event_count"] = map_df["event_count"].fillna(0)
map_df["marker_size"] = map_df["stationsklasse"].map(class_size_map).fillna(50)

# Convert station points from WGS84 (EPSG:4326) to TARGET_EPSG
stations_gdf = gpd.GeoDataFrame(
    map_df,
    geometry=gpd.points_from_xy(map_df["geo_lng"], map_df["geo_lat"]),
    crs="EPSG:4326",
).to_crs(epsg=TARGET_EPSG)

# Draw lowest event_count first so high-disruption (red) stations sit on top
stations_gdf_sorted = stations_gdf.sort_values(
    "event_count", ascending=True
).copy()

nl_geojson_path = Path("data/stations/netherlands_boundary.geojson")
nl_candidate_urls = [
    "https://raw.githubusercontent.com/datasets/geo-countries/master/data/countries.geojson",
    "https://raw.githubusercontent.com/johan/world.geo.json/master/countries/NLD.geo.json",
]

nl_gdf = None
if nl_geojson_path.exists():
  nl_gdf = gpd.read_file(nl_geojson_path)
else:
  for candidate_url in nl_candidate_urls:
    try:
      req = urllib.request.Request(
          candidate_url, headers={"User-Agent": "Mozilla/5.0"}
      )
      with urllib.request.urlopen(req, timeout=15) as resp:
        raw_bytes = resp.read()

      tmp_path = nl_geojson_path.with_suffix(".tmp.geojson")
      tmp_path.write_bytes(raw_bytes)
      candidate_gdf = gpd.read_file(tmp_path)

      for col in ["ISO_A2", "iso_a2", "ADMIN", "name", "NAME"]:
        if col in candidate_gdf.columns:
          filtered = candidate_gdf[
              candidate_gdf[col]
              .astype(str)
              .str.upper()
              .isin(["NL", "NLD", "NETHERLANDS"])
          ]
          if not filtered.empty:
            candidate_gdf = filtered
            break

      candidate_gdf.to_file(nl_geojson_path, driver="GeoJSON")
      tmp_path.unlink(missing_ok=True)
      nl_gdf = candidate_gdf
      print("Downloaded Netherlands boundary from:", candidate_url)
      break
    except (urllib.error.URLError, Exception) as err:
      print(f"Boundary source failed ({candidate_url}): {err}")

fig, ax = plt.subplots(figsize=(8.5, 9.5))

if nl_gdf is not None and not nl_gdf.empty:
  nl_gdf = (
      nl_gdf.set_crs("EPSG:4326")
      if nl_gdf.crs is None
      else nl_gdf.to_crs("EPSG:4326")
  ).to_crs(epsg=TARGET_EPSG)
  nl_gdf.plot(
      ax=ax,
      color="#f2f2f0",
      edgecolor="#7a7a7a",
      linewidth=0.9,
      zorder=1,
  )

norm = plt.Normalize(
    vmin=stations_gdf_sorted["event_count"].min(),
    vmax=stations_gdf_sorted["event_count"].max(),
)
cmap = plt.cm.YlOrRd

ax.scatter(
    stations_gdf_sorted.geometry.x,
    stations_gdf_sorted.geometry.y,
    s=stations_gdf_sorted["marker_size"],
    c=stations_gdf_sorted["event_count"],
    cmap=cmap,
    norm=norm,
    alpha=0.9,
    edgecolors="black",
    linewidths=0.65,
    zorder=3,
)

# Set Netherlands bounds in meters depending on TARGET_EPSG
if TARGET_EPSG == 28992:
  ax.set_xlim(10000, 280000)
  ax.set_ylim(305000, 620000)
  ax.set_xlabel("RD X (m)")
  ax.set_ylabel("RD Y (m)")
elif TARGET_EPSG == 3857:
  ax.set_xlim(350000, 830000)
  ax.set_ylim(6550000, 7090000)
  ax.set_xlabel("Web Mercator X (m)")
  ax.set_ylabel("Web Mercator Y (m)")

ax.set_aspect("equal", adjustable="box")

sm = plt.cm.ScalarMappable(cmap=cmap, norm=norm)
sm.set_array([])
cbar = fig.colorbar(sm, ax=ax, shrink=0.72)
cbar.set_label("Disruption Events (Dec 2025)")

# Legend for marker size by stationsklasse
legend_handles = [
    Line2D(
        [0],
        [0],
        marker="o",
        color="w",
        label=cls_name,
        markerfacecolor="#d9d9d9",
        markeredgecolor="black",
        markeredgewidth=0.7,
        markersize=(sz**0.5),
    )
    for cls_name, sz in class_size_map.items()
    if cls_name in present_known_classes
]
ax.legend(
    handles=legend_handles,
    title="Station Class (size)",
    loc="upper left",
    frameon=True,
    facecolor="white",
    framealpha=0.9,
)

ax.set_title(
    "Disruption Events & Station Class Across the Netherlands — Dec 2025"
    f" (EPSG:{TARGET_EPSG})"
)
ax.grid(True, linestyle="--", alpha=0.35, zorder=2)
save_and_show("14_netherlands_disruptions_map.png")