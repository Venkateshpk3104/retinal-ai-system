from __future__ import annotations

from pathlib import Path
import argparse
import json
import sys

ROOT_DIR = Path(__file__).resolve().parents[2]
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

from backend.rag.rag_pipeline import build_index


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Build the Retina AI local RAG index")
    parser.add_argument("--docs", default=str(Path(__file__).resolve().parent / "medical_docs"), help="Folder containing .txt docs")
    parser.add_argument("--persist", default=str(Path(__file__).resolve().parent / "chroma_db"), help="Chroma persistence folder")
    parser.add_argument("--collection", default="retina_medical", help="Collection name")
    args = parser.parse_args()

    result = build_index(
        docs_dir=Path(args.docs),
        persist_dir=Path(args.persist),
        collection_name=args.collection,
    )
    print(json.dumps(result, indent=2))
