import shutil
import urllib.error
import urllib.request
from pathlib import Path

BASE_URL = "https://opendata.rijdendetreinen.nl/public/"

FILES = [
    "services/services-2025-12.csv.gz",    # one month for quick testing
    "disruptions/disruptions-2025.csv",
    # "services/services-2024.csv.gz",
    # "services/services-2022.csv.gz",
]

EXTRA_URLS = {
    "stations/stations-2023-09.csv": (
        "https://opendata.rijdendetreinen.nl/public/stations/stations-2023-09.csv"
    ),
    "stations/Stationsnamen-met-stationsklasse-obv-NV2026-bijlage-25.pdf": (
        "https://stations.nl/wp-content/uploads/2025/12/Stationsnamen-met-stationsklasse-obv-NV2026-bijlage-25.pdf"
    ),
}

HEADERS = {"User-Agent": "Mozilla/5.0 (TIL4030 Group 17 research project)"}

data_dir = Path("data")


def download_file(url: str, dest: Path) -> None:
  dest.parent.mkdir(parents=True, exist_ok=True)
  if dest.exists():
    print(f"{dest} already exists, skipping")
    return

  print(f"Downloading {url} ...")
  tmp = dest.with_name(dest.name + ".part")
  try:
    req = urllib.request.Request(url, headers=HEADERS)
    with urllib.request.urlopen(req) as r, open(tmp, "wb") as f:
      shutil.copyfileobj(r, f)
    tmp.rename(dest)
    print(f"Saved to {dest}")
  except urllib.error.HTTPError as e:
    print(f"  FAILED ({e.code}) for {url}")
    tmp.unlink(missing_ok=True)
  except urllib.error.URLError as e:
    print(f"  FAILED ({e.reason}) for {url}")
    tmp.unlink(missing_ok=True)


for name in FILES:
  download_file(BASE_URL + name, data_dir / name)

for rel_path, url in EXTRA_URLS.items():
  download_file(url, data_dir / rel_path)