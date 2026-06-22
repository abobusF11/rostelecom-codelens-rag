"""
CodeLens RAG — CLI Indexer wrapper.

Allows indexing the codebase via:
  python index.py <path_to_folder>
as specified in the competition requirements.
"""
import sys
import argparse
from pathlib import Path

# Add project root to path
sys.path.append(str(Path(__file__).resolve().parent))

from src.indexer import extract_chunks_from_file
from src.embeddings import EmbeddingModel, EmbeddingIndex
from src.config import INDEX_CACHE


def main():
    parser = argparse.ArgumentParser(description="CodeLens RAG — Indexing Script")
    parser.add_argument(
        "folder",
        type=str,
        nargs="?",
        help="Path to Python codebase directory to index",
    )
    args = parser.parse_args()

    if args.folder:
        folder_path = Path(args.folder).resolve()
    else:
        # Default to gymhero source code
        from src.config import CODE_DIR
        folder_path = CODE_DIR

    if not folder_path.exists():
        print(f"Error: Folder '{folder_path}' does not exist.")
        sys.exit(1)

    # Smart path detection for gymhero to keep chunk ID paths consistent
    if folder_path.name == "gymhero":
        if (folder_path / "gymhero").is_dir():
            code_dir = folder_path / "gymhero"
            repo_root = folder_path
        else:
            code_dir = folder_path
            repo_root = folder_path.parent
    else:
        code_dir = folder_path
        repo_root = folder_path.parent

    print(f"Indexing Python codebase at: {code_dir}")
    print(f"Using repo root for relative paths: {repo_root}")

    py_files = sorted(code_dir.rglob("*.py"))
    print(f"Found {len(py_files)} Python files.")

    all_chunks = []
    for py_file in py_files:
        file_chunks = extract_chunks_from_file(py_file, repo_root=repo_root)
        all_chunks.extend(file_chunks)

    print(f"Extracted {len(all_chunks)} chunks (functions, classes, methods).")

    # Load model and build index
    model = EmbeddingModel()
    emb_index = EmbeddingIndex()
    emb_index.build(all_chunks, model)

    # Save to index cache
    emb_index.save(INDEX_CACHE)
    print("✓ Indexing completed successfully!")


if __name__ == "__main__":
    main()
