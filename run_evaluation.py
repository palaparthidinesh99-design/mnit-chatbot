"""
Workspace Root Entrypoint — Run RAG Evaluation Suite
Usage:
    python run_evaluation.py --mode [simple|hybrid|all|charts]
"""
import argparse
import sys
from evaluation.simple_rag_eval import run_simple_rag_evaluation
from evaluation.hybrid_rag_eval import run_hybrid_rag_evaluation
from evaluation.plot_results import generate_evaluation_plots

def main():
    parser = argparse.ArgumentParser(description="MNIT RAG Evaluation Suite CLI")
    parser.add_argument(
        "--mode",
        choices=["simple", "hybrid", "all", "charts"],
        default="all",
        help="Evaluation mode: 'simple' (Evaluation 1), 'hybrid' (Evaluation 2), 'all' (both + charts), or 'charts' (plots only)."
    )
    parser.add_argument(
        "--sample-size",
        type=int,
        default=None,
        help="Optional: number of questions to evaluate (for fast testing)."
    )

    args = parser.parse_args()

    if args.mode == "simple":
        print("Running Evaluation 1: Simple RAG Benchmark...")
        run_simple_rag_evaluation(sample_size=args.sample_size)

    elif args.mode == "hybrid":
        print("Running Evaluation 2: Hybrid RAG Benchmark...")
        run_hybrid_rag_evaluation(sample_size=args.sample_size)

    elif args.mode == "charts":
        print("Generating evaluation comparison charts...")
        generate_evaluation_plots()

    elif args.mode == "all":
        print("Running full dual evaluation suite (Simple RAG & Hybrid RAG)...")
        run_simple_rag_evaluation(sample_size=args.sample_size)
        run_hybrid_rag_evaluation(sample_size=args.sample_size)
        generate_evaluation_plots()

if __name__ == "__main__":
    main()
