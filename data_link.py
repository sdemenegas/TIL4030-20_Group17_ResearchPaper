"""
Linking + dataset preparation
===========================================
Output: one row per disruption x affected station, with
  - disruption characteristics (cause, duration, timing)
  - ProRail station class
  - delays and cancellations of the train stops at that station during the
    disruption (start -> end + window), plus the station's normal level
"""

import re
from pathlib import Path

import duckdb
import pandas as pd
import pdfplumber

TZ = "Europe/Amsterdam"


def to_local(s):
    """Timestamps -> Amsterdam local time without tz (works with or without +01:00 offsets)."""
    try:
        t = pd.to_datetime(s, errors="coerce")
    except ValueError:                          # mixed offsets (winter/summer time)
        t = pd.to_datetime(s, errors="coerce", utc=True)
    return t.dt.tz_convert(TZ).dt.tz_localize(None) if t.dt.tz is not None else t


NAME_FIXES = {
    "'s-hertogenbosch": "hertogenbosch ( -)",
    "'s-hertogenbosch oost": "hertogenbosch oost -)",
    "arnhem centraal": "arnhemcentraal",
    "amersfoort centraal": "amersfoortcentraal",
    "breda-prinsenbeek": "breda prinsenbeek",
    "houthem-st. gerlach": "houthem-st.gerlach",
    "den haag laan v noi": "den haag laan van noi",
    "alphen a/d rijn": "alphen aan denrijn",
    "boven-hardinxveld": "bovenhardinxveld",
    "'t harde": "harde ( )",
}
MANUAL_CLASSES = {                       # PDF text extraction fails for these (checked in the PDF)
    "helmond 't hout": "basis",          # name not extracted
    "leeuwarden camminghaburen": "halte",  # name split over two lines
    "leeuwarden": "plus",                # otherwise overwritten by Camminghaburen's "halte"
}

# 1. Disruptions: clean + one row per disruption x station
def load_disruptions(files, start, end):
    d = pd.concat([pd.read_csv(f) for f in files]).drop_duplicates("rdt_id")

    # station code -> name (for the station class lookup)
    station_map = {}
    for codes, names in d[["rdt_station_codes", "rdt_station_names"]].dropna().values:
        codes, names = codes.split(","), names.split(",")
        if len(codes) == len(names):
            for c, n in zip(codes, names):
                station_map.setdefault(c.strip().upper(), n.strip())

    for col in ["start_time", "end_time"]:
        d[col] = to_local(d[col])
    d = d[(d["start_time"] >= start) & (d["start_time"] < end)
          & (d["cause_group"].str.lower() != "external")
          & (d["duration_minutes"] > 0)
          & d["end_time"].notna() & d["rdt_station_codes"].notna()]

    d = d[["rdt_id", "cause_group", "statistical_cause_en", "start_time", "end_time",
           "duration_minutes", "rdt_station_codes"]]
    d = d.assign(station_code=d["rdt_station_codes"].str.split(",")).explode("station_code")
    d["station_code"] = d["station_code"].str.strip().str.upper()
    d = d.drop(columns="rdt_station_codes").drop_duplicates(["rdt_id", "station_code"])
    return d, station_map

# 2. ProRail station classes
def load_station_classes(pdf_path, station_map):
    class_re = re.compile(r"\b(kathedraal|mega|plus|basis|halte)\b", re.IGNORECASE)
    skip = ("stations (paragraaf", "onderstaande tabel", "de bepaling van",
            "b h de onderstaande", "naam van het station", "bijlage 25",
            "netverklaring", "blad ")
    by_name = {}
    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            for line in (page.extract_text() or "").splitlines():
                line = re.sub(r"\s+", " ", line).strip()
                if not line or line.lower().startswith(skip):
                    continue
                pos = 0
                for m in class_re.finditer(line):
                    name = line[pos:m.start()].strip(" -|:\t").lower()
                    if name:
                        by_name[name] = m.group(1).lower()
                    pos = m.end()
    class_map = {}
    for code, name in station_map.items():
        n = name.lower()
        if n in MANUAL_CLASSES:
            class_map[code] = MANUAL_CLASSES[n]
            continue
        n = n if n in by_name else NAME_FIXES.get(n, n)
        if n in by_name:
            class_map[code] = by_name[n]
    missing = [station_map[c] for c in station_map if c not in class_map]
    print(f"Station classes matched: {len(class_map)}/{len(station_map)}  Unmatched: {missing}")
    return class_map

# 3. Link train stops to disruptions 
def link(dis, services_files, start, end, window_min=30, delay_mode="dep_or_arr",
         delay_threshold=3):
    """delay_mode: "dep_or_arr" (departure, else arrival at terminus),
                   "arr_or_dep" (arrival, else departure at origin),
                   "departure"  (departure only)
    delay_threshold: minutes from which a train counts as delayed (n_delayed)"""
    use_dep = {"dep_or_arr": "dep_t IS NOT NULL",
               "arr_or_dep": "arr_t IS NULL",
               "departure": "TRUE"}[delay_mode]
    files = ", ".join(f"'{f}'" for f in services_files)

    con = duckdb.connect()
    con.execute(f"SET TimeZone = '{TZ}'")
    con.register("dis", dis)
    return con.execute(f"""
    WITH raw AS (   -- only the needed columns; on-time stops are kept
        SELECT UPPER("Stop:Station code") AS station_code,
               timezone('{TZ}', TRY_CAST("Stop:Arrival time"   AS TIMESTAMPTZ)) AS arr_t,
               timezone('{TZ}', TRY_CAST("Stop:Departure time" AS TIMESTAMPTZ)) AS dep_t,
               TRY_CAST("Stop:Arrival delay"   AS DOUBLE)  AS arr_d,
               TRY_CAST("Stop:Departure delay" AS DOUBLE)  AS dep_d,
               COALESCE(TRY_CAST("Stop:Arrival cancelled"   AS BOOLEAN), FALSE) AS arr_c,
               COALESCE(TRY_CAST("Stop:Departure cancelled" AS BOOLEAN), FALSE) AS dep_c
        FROM read_csv([{files}], all_varchar = true, union_by_name = true)
    ),
    stops AS (
        SELECT station_code,
               CASE WHEN {use_dep} THEN dep_t ELSE arr_t END AS t,
               GREATEST(COALESCE(CASE WHEN {use_dep} THEN dep_d ELSE arr_d END, 0), 0) AS delay,
               CASE WHEN {use_dep} THEN dep_c ELSE arr_c END AS cancelled
        FROM raw
    ),
    s AS (SELECT * FROM stops
          WHERE t >= TIMESTAMP '{start}' AND t < TIMESTAMP '{end}' + INTERVAL 2 DAY),
    in_dis AS (     -- stops inside any disruption window at their station
        SELECT DISTINCT s.station_code, s.t
        FROM s JOIN dis d ON s.station_code = d.station_code
         AND s.t BETWEEN d.start_time AND d.end_time + INTERVAL {window_min} MINUTE
    ),
    base AS (       -- normal level: disruption-free stops, per station x month x weekday x hour
        SELECT s.station_code, DATE_TRUNC('month', s.t) AS mon,
               DAYOFWEEK(s.t) AS dow, HOUR(s.t) AS hr,
               AVG(CASE WHEN cancelled THEN NULL ELSE delay END) AS base_delay,
               AVG(CAST(cancelled AS DOUBLE))                     AS base_cancel_rate
        FROM s ANTI JOIN in_dis USING (station_code, t)
        GROUP BY ALL
    )
    SELECT d.rdt_id, d.station_code, d.cause_group, d.statistical_cause_en,
           d.start_time, d.duration_minutes,
           COUNT(*)                                            AS n_stops,
           SUM(CAST(s.cancelled AS INT))                       AS n_cancelled,
           SUM(CAST(NOT s.cancelled AND s.delay >= {delay_threshold} AS INT)) AS n_delayed,
           SUM(CASE WHEN s.cancelled THEN 0 ELSE s.delay END)  AS total_delay,
           AVG(CASE WHEN s.cancelled THEN NULL ELSE s.delay END) AS mean_delay,
           AVG(b.base_delay)                                   AS base_delay,
           AVG(b.base_cancel_rate)                             AS base_cancel_rate
    FROM dis d
    JOIN s ON s.station_code = d.station_code
          AND s.t BETWEEN d.start_time AND d.end_time + INTERVAL {window_min} MINUTE
    LEFT JOIN base b ON b.station_code = s.station_code AND b.mon = DATE_TRUNC('month', s.t)
                    AND b.dow = DAYOFWEEK(s.t) AND b.hr = HOUR(s.t)
    GROUP BY ALL
    """).df()

# 4. Combined
def run_linking(disruption_files, services_files, station_pdf, start, end,
                window_min=30, delay_mode="dep_or_arr", delay_threshold=3,
                out_dir="data/linked"):
    dis, station_map = load_disruptions(disruption_files, start, end)
    n = dis.groupby("rdt_id").size()
    print(f"Disruptions: {len(n)} | stations listed per disruption: "
          f"median {n.median():.0f}, max {n.max()}")

    class_map = load_station_classes(station_pdf, station_map)
    df = link(dis, services_files, start, end, window_min, delay_mode, delay_threshold)

    df["stationsklasse"] = df["station_code"].map(class_map)
    print(f"Disruption x station rows: {len(dis)} | with train stops: {len(df)} | "
          f"without station class (dropped): {df['stationsklasse'].isna().sum()}")
    df = df.dropna(subset=["stationsklasse"])

    df = df[["rdt_id", "station_code", "stationsklasse",               # identifiers + hierarchy
             "cause_group", "statistical_cause_en",                    # disruption characteristics
             "start_time", "duration_minutes",
             "n_stops", "n_cancelled", "n_delayed",                    # outcomes
             "mean_delay", "total_delay",
             "base_delay", "base_cancel_rate"]]                        # normal level
    print(df.groupby("stationsklasse")[["mean_delay", "base_delay"]].agg(["size", "mean"]).round(2))

    Path(out_dir).mkdir(parents=True, exist_ok=True)
    out = Path(out_dir) / f"linked_{start}_{end}_{delay_mode}_w{window_min}.csv"
    df.to_csv(out, index=False)
    print("Saved:", out)
    return df


if __name__ == "__main__":
    files = dict(
        disruption_files=["data/disruptions/disruptions-2025.csv"],
        services_files=["data/services/services-2025-12.csv.gz"],
        station_pdf="data/stations/Stationsnamen-met-stationsklasse-obv-NV2026-bijlage-25.pdf",
        start="2025-12-01", end="2026-01-01",
    )

    run_linking(**files)                              # main: dep_or_arr, +30 min
    run_linking(**files, window_min=0)                # sensitivity: official window only
    run_linking(**files, window_min=60)               # sensitivity: +60 min
    run_linking(**files, delay_mode="arr_or_dep")     # sensitivity: arrival first

# add files to the lists and change start/end
# sensitivity: rerun with window_min=0 / 60, or delay_mode="arr_or_dep" / "departure"