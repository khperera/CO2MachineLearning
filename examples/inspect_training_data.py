"""Inspect a bundled CO2 experiment without importing the training stack."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = ("t1", "eta", "tau", "Pressure", "Temperature", "r")


def summarize(path):
    path = Path(path)
    raw = path.read_bytes()
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        fields = reader.fieldnames or []
        missing = sorted(set(REQUIRED) - set(fields))
        if missing:
            raise ValueError("Missing columns: " + ", ".join(missing))
        rows = list(reader)
    if not rows:
        raise ValueError("The data file has no observations.")
    values = {name: [] for name in REQUIRED}
    for index, row in enumerate(rows, 2):
        for name in REQUIRED:
            try:
                value = float(row[name])
            except (TypeError, ValueError) as exc:
                raise ValueError(f"Row {index}: {name} must be numeric.") from exc
            if not math.isfinite(value):
                raise ValueError(f"Row {index}: {name} must be finite.")
            values[name].append(value)
    if any(v <= 0 for name in ("t1", "eta") for v in values[name]):
        raise ValueError("Time (t1) and viscosity (eta) must be positive.")
    if any(b < a for a, b in zip(values["t1"], values["t1"][1:])):
        raise ValueError("Time (t1) must not decrease.")
    return {
        "dataset": path.name, "sha256": hashlib.sha256(raw).hexdigest(),
        "rows": len(rows), "columns": fields,
        "ranges": {name: {"min": min(v), "max": max(v)} for name, v in values.items()},
        "interpretation": "Observed input ranges only; no fit or inferred diffusivity.",
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT / "TrainingData/80-130.csv")
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        result = summarize(args.input)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    text = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(text, encoding="utf-8")
    print(text, end="")


if __name__ == "__main__":
    main()
