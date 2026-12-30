"""Prepare benchmark datasets in the X/y format used by src.data.load_dataset."""

import argparse
import csv
import hashlib
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
from urllib.request import urlopen

import numpy as np
import pandas as pd

from src.data import DATA_DIR


REVISION = "e528c86b77219791d026d732f618efb0c7bde3c1"
SOURCE_ROOT = f"https://media.githubusercontent.com/media/ineveLoppiliF/Online-Isolation-Forest/{REVISION}/datasets"
INSECTS_FILE = "insects_ae-aegypti-female_cx-quinq-male_ae-albopictus-male.csv"
INSECTS_DRIFT = (51_255, 74_381, 100_944, 142_291, 152_207)
SYNTHETIC_DRIFT = 15_000
SYNTHETIC_SEED = 42

# Source path and verified shape of each released CSV.
SOURCES = {
    "annthyroid": ("stationary/ifor/Annthyroid.csv", 7_200, 6),
    "donors": ("stationary/hst/donors.csv", 619_326, 10),
    "forestcover": ("stationary/ifor/ForestCover.csv", 286_048, 10),
    "fraud": ("stationary/hst/fraud.csv", 284_807, 29),
    "http": ("stationary/ifor/Http.csv", 567_498, 3),
    "mammography": ("stationary/ifor/Mammography.csv", 11_183, 6),
    "mulcross": ("stationary/ifor/Mulcross.csv", 262_144, 4),
    "nyc_taxi_shingle": ("stationary/rrcf/nyc_taxi_shingle.csv", 10_273, 48),
    "satellite": ("stationary/ifor/Satellite.csv", 6_435, 36),
    "shuttle": ("stationary/ifor/Shuttle.csv", 49_097, 9),
    "smtp": ("stationary/ifor/Smtp.csv", 95_156, 3),
    "insects": (f"non-stationary/kqt/{INSECTS_FILE}", 212_514, 33),
}
INSECTS_SHA256 = "c38d9b89fb6b133db5b9fe4249621b056f18f177f5832cc8b1d66a840e4eb5d3"


def load_author_csv(name, source_dir):
    relative_path, rows, columns = SOURCES[name]
    source_name = Path(relative_path).name
    local_source = source_dir / source_name if source_dir is not None else None
    with TemporaryDirectory() as work:
        if local_source is None or not local_source.is_file():
            local_source = Path(work) / source_name
            with urlopen(f"{SOURCE_ROOT}/{relative_path}", timeout=90) as response, local_source.open("wb") as handle:
                shutil.copyfileobj(response, handle)
        if name == "insects":
            digest = hashlib.sha256()
            with local_source.open("rb") as handle:
                for block in iter(lambda: handle.read(1 << 20), b""):
                    digest.update(block)
            if digest.hexdigest() != INSECTS_SHA256:
                raise ValueError(f"Unexpected checksum for {local_source}")
        frame = pd.read_csv(local_source, float_precision="round_trip")

    if frame.shape != (rows, columns + 2):
        raise ValueError(f"Unexpected shape {frame.shape} in {source_name}")
    if name == "insects" and not np.array_equal(frame.iloc[:, 0], np.arange(rows)):
        raise ValueError("INSECTS observation IDs must be in stream order")
    # All four released experiment scripts skip the first ID column and use the final column as y.
    features = np.ascontiguousarray(frame.iloc[:, 1:-1].to_numpy(dtype=np.float64))
    labels = frame.iloc[:, -1].to_numpy()
    if not np.isfinite(features).all() or set(np.unique(labels)) != {0, 1}:
        raise ValueError(f"Invalid or missing values in {source_name}")
    return features, labels.astype(np.int64)


def generate_synthetic_drift():
    rng = np.random.default_rng(SYNTHETIC_SEED)
    labels = rng.binomial(1, 0.055, size=30_000)
    features = rng.normal(size=(len(labels), 2))
    features[:, 1] += 4.0 * labels
    features[SYNTHETIC_DRIFT:] += np.array([4.0, 1.5])
    return features, labels.astype(np.int64)


def write_npz(destination, features, labels):
    if destination.exists():
        with np.load(destination) as previous:
            if not np.array_equal(previous["X"], features) or not np.array_equal(previous["y"], labels):
                raise ValueError(f"{destination} already contains different data")
    else:
        with TemporaryDirectory(dir=destination.parent) as work:
            staged = Path(work) / destination.name
            np.savez_compressed(staged, X=features, y=labels)
            staged.replace(destination)
    print(f"{destination.name}: X {features.shape}, y {labels.shape}, {labels.sum():,} anomalies", flush=True)


def prepare(names, output, source_dir=None):
    output.mkdir(parents=True, exist_ok=True)
    for name in dict.fromkeys(names):
        if name == "synthetic_drift":
            features, labels = generate_synthetic_drift()
        else:
            features, labels = load_author_csv(name, source_dir)
        write_npz(output / f"{name}.npz", features, labels)

        if name == "insects":
            write_npz(output / "insects_10.npz", features[:, :10], labels)
        if name == "satellite":
            np.save(output / "satellite_X.npy", features)
            np.save(output / "satellite_y.npy", labels)

    if any(name in {"insects", "synthetic_drift"} for name in names):
        with (output / "drift_points.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(["dataset", "stream_position"])
            writer.writerows(("insects", point) for point in INSECTS_DRIFT)
            writer.writerow(["synthetic_drift", SYNTHETIC_DRIFT])


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--datasets", nargs="+", default=["satellite", "insects", "synthetic_drift"],
                        choices=[*SOURCES, "synthetic_drift"])
    parser.add_argument("--all", action="store_true", help="Prepare all ten other stationary datasets as well")
    parser.add_argument("--out", type=Path, default=DATA_DIR)
    parser.add_argument("--source-dir", type=Path, help="Use these original CSVs when locally available")
    args = parser.parse_args(argv)
    names = [*SOURCES, "synthetic_drift"] if args.all else args.datasets
    prepare(names, args.out, args.source_dir)


if __name__ == "__main__":
    main()
