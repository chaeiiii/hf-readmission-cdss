"""Validate v5 index inputs; build only when explicitly invoked with --build."""

import argparse
from pathlib import Path

from run_demo001_education_experiment import SourcePermissions, _internal_chunks, read
from build_patient_education_index import build_index


def verify_bundle(bundle):
    catalog, chunks, grants = (bundle / name for name in ("catalog.json", "chunks.json", "permissions.json"))
    permissions = SourcePermissions(grants, catalog, chunks)
    if not permissions.knowledge_v5:
        raise ValueError("Expected internal v5 education artifacts")
    rows = _internal_chunks(read(chunks))
    catalog_ids = {item["id"]: item for item in read(catalog)["knowledge_items"]}
    for row in rows:
        item = catalog_ids[row["knowledge_id"]]
        if permissions.item_reasons(row, "rag_detail") or permissions.item_reasons(item, "rag_detail"):
            raise ValueError(f"Ineligible index chunk: {row['chunk_id']}")
    return chunks, len(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=Path(__file__).resolve().parent / "knowledge_v5")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--build", action="store_true")
    args = parser.parse_args()
    chunks, count = verify_bundle(args.bundle)
    if args.build:
        if not args.output:
            parser.error("--output must name a new index directory")
        build_index(chunks, args.output, encoder="bge-m3", device=args.device,
                    internal_education_approved=True, verified_internal_v5=True)
    print(f"Verified {count} internal v5 chunks")


if __name__ == "__main__":
    main()
