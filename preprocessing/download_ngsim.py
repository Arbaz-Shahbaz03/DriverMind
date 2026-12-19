"""Download a real contiguous subset of the official NGSIM dataset into data/raw/.

Source:
    U.S. DOT / BTS — Next Generation Simulation (NGSIM) Vehicle Trajectories
    https://data.transportation.gov/Automobiles/Next-Generation-Simulation-NGSIM-Vehicle-Trajector/8ect-6jqj

Because the full multi-site dataset contains ~11.8M rows (>2 GB), this helper
downloads a contiguous time window of US-101 highway trajectories so that
simultaneous surrounding-vehicle states are preserved while staying lightweight
for an 8 GB RAM laptop.

Usage:
    python -m preprocessing.download_ngsim
    python -m preprocessing.download_ngsim --limit 150000 --start-time 1118847000000
"""

import argparse
from pathlib import Path
import urllib.parse
import urllib.request

from utils.config_loader import PROJECT_ROOT


SOCRATA_CSV_ENDPOINT = "https://data.transportation.gov/resource/8ect-6jqj.csv"
DEFAULT_OUTPUT_PATH = PROJECT_ROOT / "data" / "raw" / "ngsim_us101_raw.csv"
DEFAULT_LOCATION = "us-101"
DEFAULT_START_TIME = 1118847000000  # ms epoch (~mid US-101 recording)
DEFAULT_LIMIT = 150000


def build_download_url(
    location: str = DEFAULT_LOCATION,
    start_time: int = DEFAULT_START_TIME,
    limit: int = DEFAULT_LIMIT,
) -> str:
    """Build a Socrata CSV query URL for a contiguous time window."""
    params = {
        "$where": f"location='{location}' AND global_time >= {start_time}",
        "$order": "global_time ASC, vehicle_id ASC",
        "$limit": str(limit),
    }
    return f"{SOCRATA_CSV_ENDPOINT}?{urllib.parse.urlencode(params)}"


def download_ngsim_subset(
    output_path: Path = DEFAULT_OUTPUT_PATH,
    location: str = DEFAULT_LOCATION,
    start_time: int = DEFAULT_START_TIME,
    limit: int = DEFAULT_LIMIT,
) -> Path:
    """Download an official NGSIM CSV slice without overwriting existing raw files."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    if output_path.exists():
        raise FileExistsError(
            f"Raw dataset file already exists and will not be overwritten: {output_path}. "
            "Delete it manually or pass a different --output path."
        )

    url = build_download_url(location=location, start_time=start_time, limit=limit)
    print(f"Downloading NGSIM ({location}, limit={limit}, start_time={start_time})...")
    print(f"Source URL: {url}")

    req = urllib.request.Request(url, headers={"User-Agent": "DriveMind-University-Project/1.0"})
    with urllib.request.urlopen(req, timeout=180) as response, output_path.open("wb") as out_file:
        while True:
            chunk = response.read(65536)
            if not chunk:
                break
            out_file.write(chunk)

    size_mb = output_path.stat().st_size / (1024 * 1024)
    print(f"Saved raw NGSIM file: {output_path} ({size_mb:.2f} MB)")
    return output_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Download an official NGSIM US-101 CSV subset.")
    parser.add_argument("--location", default=DEFAULT_LOCATION, help="NGSIM site (e.g. us-101, i-80).")
    parser.add_argument("--start-time", type=int, default=DEFAULT_START_TIME, help="Starting global_time (ms).")
    parser.add_argument("--limit", type=int, default=DEFAULT_LIMIT, help="Maximum raw rows to download.")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_PATH, help="Output CSV path in data/raw/.")
    args = parser.parse_args()

    download_ngsim_subset(
        output_path=args.output,
        location=args.location,
        start_time=args.start_time,
        limit=args.limit,
    )


if __name__ == "__main__":
    main()
