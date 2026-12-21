"""Create a new synthetic experiment permission file from the documented v7 grants."""

import argparse
import json
from pathlib import Path

from run_demo001_education_experiment import (
    BGE_INPUT, DEFAULT_MODULES, SCOPE, SYNTHETIC_RESTRICTIONS, SYNTHETIC_SCOPE, SourcePermissions, read,
)


def derive_permissions(v7_path, modules, chunks, output):
    record = read(v7_path)
    if not isinstance(record, dict) or record.get("scope") != SCOPE:
        raise ValueError("Expected the original DEMO-001 experiment permission record")
    validator = SourcePermissions(None, modules, chunks)
    migrated = {
        "scope": SYNTHETIC_SCOPE,
        **validator.artifacts,
        **SYNTHETIC_RESTRICTIONS,
        "sources": record.get("sources"),
    }
    # Revalidate every existing grant under the new scope before writing anything.
    validator._load_record(migrated)
    registry = {row["id"] for row in read(modules)["source_registry"]}
    if len(validator.grants) != 21 or set(validator.grants) != registry:
        raise ValueError("Expected exactly the 21 existing source grants in the current catalog")
    serialized = json.dumps(migrated, ensure_ascii=False, indent=2, allow_nan=False)
    with output.open("x", encoding="utf-8") as handle:
        handle.write(serialized + "\n")
    return validator.artifacts


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--from-v7", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--catalog", default=DEFAULT_MODULES, type=Path)
    parser.add_argument("--chunks", default=BGE_INPUT, type=Path)
    args = parser.parse_args()
    if args.out.resolve() == args.from_v7.resolve():
        parser.error("--out must be a new file")
    artifacts = derive_permissions(args.from_v7, args.catalog, args.chunks, args.out)
    print(json.dumps({"scope": SYNTHETIC_SCOPE, "source_count": 21, **artifacts}, indent=2))


if __name__ == "__main__":
    main()
