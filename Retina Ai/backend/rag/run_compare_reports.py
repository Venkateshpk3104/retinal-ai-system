"""Generate and compare the local fallback report and an LLM report.

Run with the project's Python environment so it picks up .env and models.
"""
from pathlib import Path
import json

from backend.rag import rag_pipeline
from backend.rag import prompts as rag_prompts


def run(prediction: str, confidence: float, top_k: int = 3):
    retrieval_query = f"Prediction: {prediction}. Confidence: {confidence:.2f}."
    chunks = rag_pipeline.retrieve_context(retrieval_query, top_k=top_k)

    # Conservative local fallback (deterministic)
    fallback = rag_pipeline._local_compose_report(prediction, confidence, chunks)

    # Relaxed LLM prompt: allow longer report and ask for 2-4 evidence bullets
    llm_prompt = rag_prompts.REPORT_PROMPT.replace("≤ 120 words", "≤ 250 words")
    llm_prompt = llm_prompt.replace("- Key evidence: 2–3 bullet items", "- Key evidence: 2–4 short bullet items (include source filename in parentheses)")
    llm_prompt = llm_prompt.format(prediction=prediction, confidence=f"{confidence:.2f}%", context=rag_pipeline._format_context(chunks))

    # Try LLM generation with higher token budget
    llm_text = rag_pipeline.llm_generate_text(llm_prompt, max_tokens=1200)
    if llm_text == "__LLM_UNAVAILABLE__" or not llm_text or llm_text.startswith("Error generating response"):
        llm_text = fallback

    out = {
        "query": retrieval_query,
        "fallback_report": fallback,
        "llm_report": llm_text,
        "retrieved": [
            {"source": c.source, "chunk_id": c.chunk_id, "text": c.text, "distance": c.distance}
            for c in chunks
        ],
    }

    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--prediction", default="Normal Retina")
    parser.add_argument("--confidence", type=float, default=96.74)
    parser.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()
    run(args.prediction, args.confidence, top_k=args.top_k)
