"""Download and clean a bounded NYC 311 Open Data sample."""

import argparse
import hashlib
import json
import sys
import urllib.parse
from pathlib import Path

import pandas as pd

BASE_URL = "https://data.cityofnewyork.us/resource/erm2-nwe9.csv"
FIELDS = [
    "unique_key",
    "created_date",
    "closed_date",
    "agency",
    "agency_name",
    "complaint_type",
    "descriptor",
    "borough",
    "status",
]
TOP_CLASSES = 12


def clean(records: pd.DataFrame) -> pd.DataFrame:
    available = [column for column in FIELDS if column in records.columns]
    data = records[available].copy()
    for column in ("agency", "agency_name", "complaint_type", "descriptor", "borough", "status"):
        if column in data:
            data[column] = data[column].fillna("").astype(str).str.strip()
    data = data[
        data["agency"].ne("")
        & data["complaint_type"].ne("")
    ].copy()
    data["text"] = (
        data["complaint_type"].str.replace(r"\s+", " ", regex=True)
        + " "
        + data["descriptor"].str.replace(r"\s+", " ", regex=True)
    ).str.strip()
    data = data[data["text"].ne("")].copy()

    counts = data["agency"].value_counts()
    keep = counts.nlargest(TOP_CLASSES).index
    data = data[data["agency"].isin(keep)].copy()

    data["created_date"] = pd.to_datetime(data["created_date"], errors="coerce", utc=True)
    data["closed_date"] = pd.to_datetime(data["closed_date"], errors="coerce", utc=True)
    data = data.dropna(subset=["created_date"])
    data = data.drop_duplicates(subset=["unique_key"])
    return data.sort_values("created_date", ascending=False).reset_index(drop=True)


def download(limit: int, raw_path: Path, sample_path: Path, processed_path: Path) -> dict:
    params = {
        "$limit": str(limit),
        "$order": "created_date DESC",
        "$select": ",".join(FIELDS),
    }
    url = BASE_URL + "?" + urllib.parse.urlencode(params)
    print(f"Downloading up to {limit:,} records from NYC Open Data...")
    frame = pd.read_csv(url)
    frame.to_csv(raw_path, index=False)
    clean_data = clean(frame)

    sample = clean_data.head(250).copy()
    sample.to_csv(sample_path, index=False)
    clean_data.to_csv(processed_path, index=False)

    sha256 = hashlib.sha256(processed_path.read_bytes()).hexdigest()
    return {
        "source": "NYC Open Data",
        "dataset_name": "311 Service Requests from 2020 to Present",
        "dataset_id": "erm2-nwe9",
        "official_resource": BASE_URL,
        "download_url": url,
        "record_limit_requested": limit,
        "raw_records": len(frame),
        "clean_records": len(clean_data),
        "target_classes": int(clean_data["agency"].nunique()),
        "processed_sha256": sha256,
        "location_columns_removed": True,
        "data_is_synthetic": False,
    }


def write_synthetic_fallback(processed_path: Path, provenance_path: Path) -> dict:
    """Create clearly labeled demo data only when the real source is unavailable."""
    agencies = ["NYPD", "DSNY", "DOT", "DEP", "HPD", "DOB"]
    examples = {
        "NYPD": ("Loud noise from a commercial property", "Noise", "Brooklyn"),
        "DSNY": ("Trash not collected for two weeks", "Sanitation", "Queens"),
        "DOT": ("Large pothole blocking traffic", "Street Condition", "Manhattan"),
        "DEP": ("Water leaking from a street main", "Water System", "Bronx"),
        "HPD": ("No heat in apartment during winter", "Heat or Hot Water", "Brooklyn"),
        "DOB": ("Illegal construction in the building", "Building/Construction", "Queens"),
    }
    rows = []
    for index in range(180):
        agency = agencies[index % len(agencies)]
        complaint, descriptor, borough = examples[agency]
        rows.append({
            "unique_key": f"DEMO-{index + 1:04d}",
            "created_date": "2024-01-01T12:00:00.000",
            "closed_date": "",
            "agency": agency,
            "agency_name": f"{agency} DEMO ORGANIZATION",
            "complaint_type": complaint,
            "descriptor": descriptor,
            "borough": borough,
            "status": "Demo",
            "text": f"{complaint} {descriptor}",
        })
    pd.DataFrame(rows).to_csv(processed_path, index=False)
    result = {
        "source": "SYNTHETIC DEMO FALLBACK",
        "data_is_synthetic": True,
        "official_resource": BASE_URL,
        "clean_records": len(rows),
        "warning": "Not real NYC 311 records; use only for a local demo when official data is unavailable.",
    }
    provenance_path.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=8000)
    parser.add_argument("--fallback-demo", action="store_true")
    args = parser.parse_args()

    if not 100 <= args.limit <= 10000:
        parser.error("--limit must be between 100 and 10000")

    root = Path(__file__).resolve().parents[1]
    raw = root / "data" / "raw" / "nyc_311_raw.csv"
    sample = root / "data" / "processed" / "nyc_311_sample.csv"
    processed = root / "data" / "processed" / "nyc_311_clean.csv"
    provenance = root / "data" / "PROVENANCE.json"
    raw.parent.mkdir(parents=True, exist_ok=True)
    processed.parent.mkdir(parents=True, exist_ok=True)

    try:
        metadata = download(args.limit, raw, sample, processed)
    except Exception as exc:
        print(f"Official download failed: {exc}", file=sys.stderr)
        if not args.fallback-demo:
            print("No demo data was created. Rerun with --fallback-demo only if needed.", file=sys.stderr)
            return 1
        metadata = write_synthetic_fallback(processed, provenance)

    if metadata["data_is_synthetic"] is False:
        metadata["license"] = "NYC Open Data Terms of Use"
        metadata["license_url"] = "https://opendata.cityofnewyork.us/overview/#terms"
        metadata["privacy"] = "Only non-personal service-request fields were retained."
    provenance.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
