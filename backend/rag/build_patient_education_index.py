"""Build separate BGE-M3 Dense and legacy E5 patient-education indexes."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory


BASE = Path(__file__).resolve().parent
DEFAULT_INPUT = BASE / "data" / "patient_education_chunks_v2.json"
DEFAULT_OUTPUT = BASE / "vectorstore" / "patient_education_v2"
# Imported by the original E5 benchmark.
MODEL_NAME = "intfloat/multilingual-e5-small"
BGE_INPUT = BASE / "data" / "patient_education_chunks_v3.json"
BGE_OUTPUT = BASE / "vectorstore" / "patient_education_v3_bge_m3"
BGE_INTERNAL_OUTPUT = BGE_OUTPUT.with_name(BGE_OUTPUT.name + "_internal")
BGE_CONFIG = {
    "model": "BAAI/bge-m3",
    "revision": "3806044eb869c8756693584f7eb5dd04ab2bdd95",
    "mode": "dense",
    "max_length": 512,
    "dimension": 1024,
    "dtype": "float32",
    "normalization": "l2",
    "metric": "inner_product",
}


class DenseEncoder:
    """Use identical BGE encoding for indexed passages and search queries."""

    def __init__(self, encoder, device=None, *, local_files_only=False):
        self.encoder = encoder
        if encoder == "bge-m3":
            from FlagEmbedding import BGEM3FlagModel
            from huggingface_hub import snapshot_download

            snapshot = snapshot_download(BGE_CONFIG["model"], revision=BGE_CONFIG["revision"],
                                         ignore_patterns=["*.bin", "imgs/*"],
                                         **({"local_files_only": True} if local_files_only else {}))
            self.model = BGEM3FlagModel(snapshot, use_fp16=False,
                                       devices=[device] if device is not None else None)
        elif encoder == "e5":
            from sentence_transformers import SentenceTransformer

            self.model = SentenceTransformer(MODEL_NAME, device=device)
        else:
            raise ValueError(f"Unknown encoder: {encoder}")

    def encode(self, texts, *, documents):
        import numpy as np

        if self.encoder == "bge-m3":
            output = self.model.encode(texts, max_length=BGE_CONFIG["max_length"],
                                       return_dense=True, return_sparse=False, return_colbert_vecs=False)
            vectors = output["dense_vecs"]
        else:
            prefix = "passage: " if documents else "query: "
            vectors = self.model.encode([prefix + text for text in texts], normalize_embeddings=True)
        vectors = np.asarray(vectors, dtype=np.float32)
        if (vectors.ndim != 2 or vectors.shape[0] != len(texts) or not vectors.shape[1]
                or not np.isfinite(vectors).all()
                or (self.encoder == "bge-m3" and vectors.shape[1] != BGE_CONFIG["dimension"])):
            raise ValueError("Invalid embedding array")
        norms = np.linalg.norm(vectors, axis=1, keepdims=True)
        if not np.isfinite(norms).all() or np.any(norms == 0):
            raise ValueError("Invalid embedding norm")
        return np.ascontiguousarray(vectors / norms)


def _review_only(chunk):
    return (chunk.get("knowledge_id") == "KN_042" or chunk.get("review_only_conflict_record") is True
            or chunk.get("patient_generation_allowed_after_review") is False
            or chunk.get("intended_retrieval_audience") == "clinician_review_only")


def _permits_ingestion(record):
    return (
        record.get("source_licensing_status") == "approved_for_AI_ingestion"
        and record.get("medical_review_status") == "approved"
        and record.get("ingestion_enabled") is True
        and record.get("artifact_state") != "offline_review_only"
    )


def _approved_sources(chunk):
    sources = chunk.get("source_records")
    refs = chunk.get("evidence_refs")
    if not isinstance(sources, list) or not sources or not isinstance(refs, list) or not refs:
        return False
    source_ids = set()
    for source in sources:
        if not isinstance(source, dict) or not _permits_ingestion(source):
            return False
        source_id = source.get("id")
        if not isinstance(source_id, str) or not source_id.strip() or source_id in source_ids:
            return False
        source_ids.add(source_id)
    return all(
        isinstance(ref, dict)
        and isinstance(ref.get("source_id"), str)
        and ref["source_id"] in source_ids
        and isinstance(ref.get("locator"), dict)
        and bool(ref["locator"])
        for ref in refs
    )


def select_approved_chunks(document):
    """Select eligible rows before loading the embedding dependencies."""
    if (
        not isinstance(document, dict)
        or document.get("artifact_type") != "patient_education_review_chunks"
        or document.get("version") not in ("v2", "v3")
        or not isinstance(document.get("chunks"), list)
    ):
        raise ValueError("Expected a patient-education v2 or v3 chunk artifact")
    if not _permits_ingestion(document) or document.get("embedding_enabled") is not True:
        return []

    approved = []
    seen_ids = set()
    for chunk in document["chunks"]:
        if not isinstance(chunk, dict):
            raise ValueError("Expected a chunk object")
        chunk_id = chunk.get("chunk_id")
        if not isinstance(chunk_id, str) or not chunk_id.strip() or chunk_id in seen_ids:
            raise ValueError("Missing or duplicate chunk ID")
        seen_ids.add(chunk_id)
        if (
            not _permits_ingestion(chunk)
            or chunk.get("embedding_enabled") is not True
            or chunk.get("review_status") != "approved"
            or not _approved_sources(chunk)
        ):
            continue

        embedding_text = chunk.get("embedding_text")
        if not isinstance(embedding_text, str) or not embedding_text.strip():
            raise ValueError(f"Missing embedding_text for approved chunk {chunk_id}")
        if (
            not isinstance(chunk.get("applicability"), dict)
            or not isinstance(chunk.get("generation_constraints"), dict)
            or not isinstance(chunk.get("limitations"), list)
        ):
            raise ValueError(f"Missing applicability or generation restrictions for {chunk_id}")
        approved.append(chunk)
    return approved


def _internal_chunks(document):
    rows = document["chunks"]
    v3 = document["version"] == "v3" and len(rows) == 42
    v4 = (document["version"] == "v4" and document.get("internal_synthetic_revision") == 5
          and document.get("counts", {}).get("retrieval_chunks") == len(rows) and bool(rows))
    if (not (v3 or v4)
            or document.get("patient_release_enabled") is not False
            or any(not isinstance(row, dict) or row.get("patient_release_enabled") is not False
                   or _review_only(row) or not isinstance(row.get("chunk_id"), str)
                   or not row["chunk_id"].strip() or not isinstance(row.get("embedding_text"), str)
                   or not row["embedding_text"].strip() for row in rows)
            or len({row["chunk_id"] for row in rows}) != len(rows)):
        raise ValueError("Invalid internal education chunk version, inventory, or release status")
    return rows


def _output_path(output_path, encoder, internal):
    if output_path is not None:
        return Path(output_path)
    if encoder == "e5":
        return DEFAULT_OUTPUT
    return BGE_INTERNAL_OUTPUT if internal else BGE_OUTPUT


def build_index(input_path=None, output_path=None, *, encoder="bge-m3", device=None,
                internal_education_approved=False, verified_internal_v5=False):
    if encoder not in ("bge-m3", "e5") or (internal_education_approved and encoder != "bge-m3"):
        raise ValueError("Internal education mode requires the BGE-M3 encoder")
    if input_path is None:
        input_path = BGE_INPUT if encoder == "bge-m3" else DEFAULT_INPUT
    document = json.loads(Path(input_path).read_text(encoding="utf-8-sig"))
    if internal_education_approved:
        if document.get("version") == "v4" and not verified_internal_v5:
            raise ValueError("Use the v5 index preparation tool to verify source permissions first")
        chunks = _internal_chunks(document)
    else:
        chunks = [row for row in select_approved_chunks(document) if not _review_only(row)]
    if not chunks:
        raise ValueError("No approved patient-education chunks. Indexing blocked.")

    output_path = _output_path(output_path, encoder, internal_education_approved)
    if encoder == "bge-m3" and output_path.resolve() == DEFAULT_OUTPUT.resolve():
        raise ValueError("Use a separate directory for the BGE-M3 index")
    if internal_education_approved and output_path.resolve() == BGE_OUTPUT.resolve():
        raise ValueError("Use a separate directory for the internal education index")
    if output_path.exists() or output_path.is_symlink():
        raise FileExistsError(f"Index directory already exists: {output_path}")

    import faiss

    model = DenseEncoder(encoder, device)
    vectors = model.encode([chunk["embedding_text"] for chunk in chunks], documents=True)
    index = faiss.IndexFlatIP(vectors.shape[1])
    index.add(vectors)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_path.parent) as staging:
        staged_index = Path(staging) / "index"
        staged_index.mkdir()
        faiss.write_index(index, str(staged_index / "documents.faiss"))
        with (staged_index / "metadata.json").open("w", encoding="utf-8", newline="\n") as handle:
            json.dump(chunks, handle, ensure_ascii=False, indent=2)
            handle.write("\n")
        if encoder == "bge-m3":
            manifest = {
                "format_version": 1, "encoder": BGE_CONFIG, "input_version": document["version"],
                "chunk_count": index.ntotal, "internal_education_approved": internal_education_approved,
                "purpose": "internal_education_only" if internal_education_approved else "approved_retrieval",
                "source_licensing_status": document.get("source_licensing_status"),
                "medical_review_status": document.get("medical_review_status"),
                "patient_release_enabled": False,
            }
            (staged_index / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        staged_index.rename(output_path)
    return index.ntotal


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--encoder", choices=("bge-m3", "e5"), default="bge-m3")
    parser.add_argument("--device")
    parser.add_argument("--internal-education-approved", action="store_true")
    args = parser.parse_args()
    output = _output_path(args.output, args.encoder, args.internal_education_approved)
    try:
        count = build_index(args.input, output, encoder=args.encoder, device=args.device,
                            internal_education_approved=args.internal_education_approved)
    except (ValueError, OSError, ImportError) as exc:
        parser.exit(1, f"{exc}\n")
    print(f"Saved {count} chunks to {output}")


if __name__ == "__main__":
    main()
