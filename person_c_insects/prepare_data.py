"""Download and validate the paper's INSECTS stream and create a synthetic stream."""

import argparse
import hashlib
import json
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parent
UPSTREAM_REVISION = "e528c86b77219791d026d732f618efb0c7bde3c1"
UPSTREAM_REPOSITORY = "https://github.com/ineveLoppiliF/Online-Isolation-Forest"
DATA_FILENAME = "insects_ae-aegypti-female_cx-quinq-male_ae-albopictus-male.csv"
DATA_URL = (
    "https://media.githubusercontent.com/media/ineveLoppiliF/Online-Isolation-Forest/"
    f"{UPSTREAM_REVISION}/datasets/non-stationary/kqt/{DATA_FILENAME}"
)
DATA_SHA256 = "c38d9b89fb6b133db5b9fe4249621b056f18f177f5832cc8b1d66a840e4eb5d3"
FEATURES = [f"x{i}" for i in range(33)]
INSECTS_ROWS = 212_514
INSECTS_DRIFT_POINTS = (51_255, 74_381, 100_944, 142_291, 152_207)
SYNTHETIC_DRIFT_POINT = 15_000
SYNTHETIC_SEED = 42


def load_insects(path):
    with path.open("rb") as source:
        digest = hashlib.file_digest(source, "sha256").hexdigest()
    if digest != DATA_SHA256:
        raise ValueError(f"Unexpected INSECTS checksum for {path}: {digest}")

    stream = pd.read_csv(path, float_precision="round_trip")
    if stream.columns.tolist() != ["id", *FEATURES, "y"] or len(stream) != INSECTS_ROWS:
        raise ValueError("Unexpected INSECTS columns or row count")
    if not np.array_equal(stream["id"], np.arange(INSECTS_ROWS)):
        raise ValueError("INSECTS rows are out of stream order")
    if set(stream["y"].unique()) != {0, 1} or not np.isfinite(stream[FEATURES]).all().all():
        raise ValueError("Invalid INSECTS labels or features")
    return stream


def generate_synthetic_stream():
    """Shift both Gaussian populations at a known point in the stream."""
    rng = np.random.default_rng(SYNTHETIC_SEED)
    ids = np.arange(30_000)
    labels = rng.binomial(1, 0.055, size=len(ids))
    regime = (ids >= SYNTHETIC_DRIFT_POINT).astype(int)
    observations = rng.normal(size=(len(ids), 2))
    observations[:, 1] += 4.0 * labels
    observations += regime[:, None] * np.array([4.0, 1.5])
    return pd.DataFrame({
        "id": ids, "x0": observations[:, 0], "x1": observations[:, 1], "y": labels,
        "regime": regime,
    })


def write_csv(frame, destination, gzip=False):
    temporary = destination.with_name(destination.name + ".tmp")
    compression = {"method": "gzip", "compresslevel": 6, "mtime": 0} if gzip else None
    frame.to_csv(temporary, index=False, compression=compression)
    temporary.replace(destination)


def prepare(output, source=None):
    output.mkdir(parents=True, exist_ok=True)
    if source is None:
        with TemporaryDirectory() as scratch:
            download = Path(scratch) / DATA_FILENAME
            with urlopen(DATA_URL, timeout=60) as response, download.open("wb") as target:
                shutil.copyfileobj(response, target)
            insects = load_insects(download)
    else:
        insects = load_insects(source)

    for dimensions in (10, 33):
        columns = ["id", *FEATURES[:dimensions], "y"]
        write_csv(insects[columns], output / f"insects_{dimensions}_features.csv.gz", gzip=True)
    synthetic = generate_synthetic_stream()
    write_csv(synthetic, output / "synthetic_drift.csv.gz", gzip=True)
    write_csv(pd.DataFrame({
        "dataset": ["INSECTS"] * len(INSECTS_DRIFT_POINTS) + ["synthetic"],
        "stream_position": [*INSECTS_DRIFT_POINTS, SYNTHETIC_DRIFT_POINT],
    }), output / "drift_points.csv")

    manifest = {
        "insects": {
            "source": DATA_URL,
            "source_sha256": DATA_SHA256,
            "upstream_git_revision": UPSTREAM_REVISION,
            "dataset_citation": "Souza, Reis, Maletzke & Batista (2020), doi:10.1007/s10618-020-00698-5",
            "rows": len(insects),
            "anomalies": int(insects.y.sum()),
            "anomaly_rate": float(insects.y.mean()),
            "feature_columns_10": FEATURES[:10],
            "feature_columns_33": FEATURES,
            "inlier_classes": ["ae-aegypti-female", "cx-quinq-male"],
            "anomaly_class": "ae-albopictus-male",
            "drift_positions_from_authors": list(INSECTS_DRIFT_POINTS),
        },
        "synthetic": {
            "rows": len(synthetic),
            "anomalies": int(synthetic.y.sum()),
            "seed": SYNTHETIC_SEED,
            "anomaly_probability": 0.055,
            "first_post_drift_id": SYNTHETIC_DRIFT_POINT,
            "post_drift_translation": [4.0, 1.5],
        },
        "label_convention": {"0": "normal", "1": "anomaly"},
    }
    (output / "data_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"INSECTS: {len(insects):,} rows, {insects.y.sum():,} anomalies ({insects.y.mean():.2%})")
    print(f"Synthetic: {len(synthetic):,} rows, {synthetic.y.sum():,} anomalies, drift at {SYNTHETIC_DRIFT_POINT:,}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "data")
    parser.add_argument("--source", type=Path, help="Use a local copy of the exact source CSV")
    args = parser.parse_args()
    prepare(args.out, args.source)
