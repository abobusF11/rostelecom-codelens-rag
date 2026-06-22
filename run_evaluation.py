"""
CodeLens RAG — Evaluation pipeline.

Indexes the codebase, runs all eval questions through the hybrid
search engine, and produces results.json for scoring with score.py.
"""
import json
import subprocess
import sys
import time
from pathlib import Path

from src.config import (
    CACHE_DIR,
    EVAL_QUESTIONS,
    INDEX_CACHE,
    SCORE_SCRIPT,
    TOP_K,
)
from src.embeddings import EmbeddingIndex, EmbeddingModel
from src.indexer import index_codebase
from src.search import HybridSearchEngine

PROJECT_ROOT = Path(__file__).resolve().parent


def build_or_load_index() -> tuple:
    """Build embedding index from scratch or load from cache.

    Returns:
        (EmbeddingModel, EmbeddingIndex)
    """
    model = EmbeddingModel()
    emb_index = EmbeddingIndex()

    if emb_index.load(INDEX_CACHE):
        print(f"✓ Loaded cached index ({len(emb_index.chunks)} chunks)")
    else:
        print("Building index from scratch...")
        chunks = index_codebase()
        print(f"  Extracted {len(chunks)} chunks")
        emb_index.build(chunks, model)
        emb_index.save(INDEX_CACHE)
        print(f"✓ Index built and cached")

    return model, emb_index


def run_evaluation(
    alpha: float = 0.55,
    use_enhancement: bool = True,
) -> dict:
    """Run the full evaluation pipeline.

    Returns:
        dict with keys: results, score_output, total_score, elapsed
    """
    t0 = time.time()

    # 1. Build/load index
    model, emb_index = build_or_load_index()

    # 2. Create search engine
    engine = HybridSearchEngine(emb_index, model, alpha=alpha)

    # 3. Load eval questions
    questions = json.loads(EVAL_QUESTIONS.read_text(encoding="utf-8"))
    print(f"\nEvaluating {len(questions)} questions (alpha={alpha})...\n")

    # 4. Run search for each question
    results = []
    for q in questions:
        qid = q["question_id"]
        query = q["query"]

        search_results = engine.search(
            query, top_k=TOP_K, use_enhancement=use_enhancement,
        )
        top5_ids = [r.chunk.chunk_id for r in search_results]

        # Pad to exactly 5 if needed
        while len(top5_ids) < 5:
            top5_ids.append("")

        results.append({
            "question_id": qid,
            "top_5_chunks": top5_ids[:5],
        })

        # Print per-question details
        correct = set(q.get("correct_chunk_ids", []))
        found = sum(1 for cid in top5_ids[:5] if cid in correct)
        status = "✓" if found == len(correct) else "○"
        print(f"  {status} {qid} [{q.get('difficulty', '?')}, {q.get('language', '?')}]"
              f" found {found}/{len(correct)}")
        for r in search_results:
            marker = "  ★" if r.chunk.chunk_id in correct else "   "
            print(f"    {marker} {r.rank}. {r.chunk.chunk_id} (score={r.score:.4f})")

    # 5. Save results.json
    results_path = PROJECT_ROOT / "results.json"
    results_path.write_text(
        json.dumps(results, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    print(f"\n✓ Saved {results_path}")

    # 6. Run score.py
    elapsed = time.time() - t0
    print(f"\nTotal time: {elapsed:.1f}s\n")
    print("=" * 50)

    score_output = ""
    total_score = 0.0
    try:
        result = subprocess.run(
            [
                sys.executable,
                str(SCORE_SCRIPT),
                "--predictions", str(results_path),
                "--questions", str(EVAL_QUESTIONS),
            ],
            capture_output=True,
            text=True,
        )
        score_output = result.stdout
        print(score_output)
        if result.stderr:
            print(result.stderr, file=sys.stderr)

        # Parse total score
        for line in score_output.splitlines():
            if line.strip().startswith("Total score:"):
                total_score = float(line.strip().split(":")[1].strip())
    except Exception as e:
        print(f"Error running score.py: {e}")

    return {
        "results": results,
        "score_output": score_output,
        "total_score": total_score,
        "elapsed": elapsed,
    }


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="CodeLens RAG Evaluation")
    parser.add_argument("--alpha", type=float, default=0.55,
                        help="Dense search weight (default: 0.55)")
    parser.add_argument("--no-enhance", action="store_true",
                        help="Disable query enhancement")
    parser.add_argument("--rebuild", action="store_true",
                        help="Force rebuild index (ignore cache)")
    args = parser.parse_args()

    if args.rebuild and INDEX_CACHE.exists():
        INDEX_CACHE.unlink()
        print("Cache cleared, will rebuild index.")

    result = run_evaluation(
        alpha=args.alpha,
        use_enhancement=not args.no_enhance,
    )
    print(f"\n{'='*50}")
    print(f"FINAL SCORE: {result['total_score']:.3f}")
    print(f"{'='*50}")
