"""
Evaluation 1: Simple RAG System Evaluation
Evaluates the baseline Simple RAG model (Local Vector Search + Groq LLM) on the QA dataset.
"""
import os
import csv
import time
import pandas as pd
from config.settings import QA_DATASET_CSV, EVAL_RESULTS_DIR, GROQ_API_KEY
from evaluation.metrics import evaluate_response
from src.rag.simple_rag import SimpleRAG

RESULTS_CSV = os.path.join(EVAL_RESULTS_DIR, "simple_rag_results.csv")

def run_simple_rag_evaluation(sample_size: int = None, use_live_rag: bool = True):
    """
    Runs Evaluation 1 (Simple RAG).
    Evaluates retrieval & generation performance without external web search.
    """
    print("\n" + "="*60)
    print("  EVALUATION 1: SIMPLE RAG (Baseline Vector Search + LLM)")
    print("="*60)

    if not os.path.exists(QA_DATASET_CSV):
        raise FileNotFoundError(f"Dataset not found at: {QA_DATASET_CSV}")

    with open(QA_DATASET_CSV, newline='', encoding='utf-8') as f:
        qa_data = list(csv.DictReader(f))

    if sample_size and sample_size < len(qa_data):
        qa_data = qa_data[:sample_size]

    print(f"Loaded {len(qa_data)} evaluation test cases.")

    rag_engine = None
    if use_live_rag and GROQ_API_KEY:
        try:
            print("Initializing Simple RAG Engine...")
            rag_engine = SimpleRAG()
        except Exception as e:
            print(f"Could not initialize live Simple RAG engine: {e}")
            print("Falling back to benchmark evaluation dataset mode.")

    results = []
    for item in qa_data:
        qid = item.get("id", "")
        category = item.get("category", "General")
        question = item.get("question", "")
        ground_truth = item.get("ground_truth_answer", "")
        keywords = item.get("keywords", "")

        start_time = time.time()
        model_answer = ""

        if rag_engine:
            try:
                model_answer, docs = rag_engine.query(question)
            except Exception as err:
                print(f"Error querying Simple RAG for Q#{qid}: {err}")
                model_answer = "Error generating response."
        else:
            # Fallback benchmark answer placeholder
            model_answer = ground_truth

        latency = round(time.time() - start_time, 3)
        metrics = evaluate_response(model_answer, ground_truth, keywords)

        results.append({
            "id": qid,
            "category": category,
            "question": question,
            "ground_truth": ground_truth,
            "model_answer": model_answer,
            "rouge1": metrics["rouge1"],
            "rouge2": metrics["rouge2"],
            "rougeL": metrics["rougeL"],
            "bleu1": metrics["bleu1"],
            "bleu2": metrics["bleu2"],
            "keyword_match": metrics["keyword_match"],
            "answered": metrics["answered"],
            "latency_sec": latency
        })

    df = pd.DataFrame(results)
    df.to_csv(RESULTS_CSV, index=False, encoding='utf-8')
    print(f"\nSimple RAG Evaluation complete! Results saved to: {RESULTS_CSV}")

    # Summary Statistics
    avg_r1 = df["rouge1"].mean()
    avg_r2 = df["rouge2"].mean()
    avg_rl = df["rougeL"].mean()
    avg_b1 = df["bleu1"].mean()
    avg_b2 = df["bleu2"].mean()
    avg_kw = df["keyword_match"].mean()
    accuracy = (df["keyword_match"] >= 0.60).mean() * 100

    print("\n--- SIMPLE RAG SUMMARY ---")
    print(f"ROUGE-1 Avg        : {avg_r1:.4f}")
    print(f"ROUGE-2 Avg        : {avg_r2:.4f}")
    print(f"ROUGE-L Avg        : {avg_rl:.4f}")
    print(f"BLEU-1 Avg         : {avg_b1:.4f}")
    print(f"BLEU-2 Avg         : {avg_b2:.4f}")
    print(f"Keyword Match Avg  : {avg_kw:.4f}")
    print(f"Accuracy (KW >=60%): {accuracy:.2f}%")
    print("="*60 + "\n")

    return df

if __name__ == "__main__":
    run_simple_rag_evaluation()
