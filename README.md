# Hybrid RAG Chatbot for MNIT Jaipur 🚀

A comprehensive, enterprise-ready Retrieval-Augmented Generation (RAG) based AI assistant tailored for Malaviya National Institute of Technology (MNIT) Jaipur. This project implements a **Hybrid RAG** approach (local institutional documents + Tavily live web search fallback) and features a dual-evaluation suite comparing **Simple RAG** vs. **Hybrid RAG**.

---

## 🌟 Key Features

- **Interactive Web Interface**: Clean, modern web chat UI powered by FastAPI and vanilla JavaScript.
- **Local Vector Knowledge Base**: Encapsulates official MNIT Jaipur text records into a local ChromaDB vector database using `all-MiniLM-L6-v2` embeddings.
- **Fast & Powerful LLM**: Powered by `llama-3.3-70b-versatile` via the high-speed [Groq API](https://console.groq.com/).
- **Live Web Search Fallback**: Integrates [Tavily API](https://tavily.com/) to search verified academic domains (`mnit.ac.in`, `nirfindia.org`, etc.) when local documents lack context.
- **Dual-Evaluation Benchmark Suite**:
  - **Evaluation 1 (`evaluation/simple_rag_eval.py`)**: Evaluates baseline pure vector-search RAG (Simple RAG).
  - **Evaluation 2 (`evaluation/hybrid_rag_eval.py`)**: Evaluates Hybrid RAG combining local vector search + live web search fallback.
  - **Automated Visualization**: Generates NLP metric comparison bar charts, overall accuracy, per-category breakdown, and radar charts.

---

## 📁 Clean Project Structure

```text
rag/
├── config/                  # Configuration settings & environment variables
│   ├── settings.py          # Centralized path resolution & model configs
│   ├── .env.example
│   └── .env
├── data/                    # Knowledge base documents and datasets
│   ├── mnit_data/           # 12 Raw MNIT institutional text documents
│   └── datasets/            # QA Evaluation dataset (evaluation_qa_dataset.csv)
├── vectorstore/             # ChromaDB persistent vector database storage
│   └── chroma_db/
├── src/                     # Application Source Code
│   ├── rag/                 # Core RAG Modules
│   │   ├── embeddings.py    # Local SentenceTransformer embeddings
│   │   ├── vector_store.py  # ChromaDB indexing & vector retrieval logic
│   │   ├── llm.py           # Groq LLM client initialization
│   │   ├── web_search.py    # Tavily web search fallback integration
│   │   ├── simple_rag.py    # Simple RAG Pipeline (Local Context + LLM)
│   │   ├── hybrid_rag.py    # Hybrid RAG Pipeline (Local Context + Web Search + LLM)
│   │   └── direct_qa.py     # Fast-path rule-based direct answer lookup
│   └── web/                 # Web Application
│       ├── app.py           # FastAPI Web Server & API backend
│       └── static/          # HTML/CSS/JS Web Frontend
├── evaluation/              # Dual Evaluation & Benchmarking Suite
│   ├── metrics.py           # ROUGE-1/2/L, BLEU-1/2, Keyword Match, Accuracy
│   ├── simple_rag_eval.py   # Evaluation 1: Simple RAG System Benchmark
│   ├── hybrid_rag_eval.py   # Evaluation 2: Hybrid RAG System Benchmark
│   ├── plot_results.py      # Automated Visualization & Chart Generator
│   ├── results/             # Benchmark output CSV files
│   └── charts/              # Generated performance comparison charts (.png)
├── docs/                    # Architecture diagrams & evaluation reports
│   ├── architecture_flowchart.png
│   ├── evaluation_report.md
│   ├── rag_evaluation_report.md
│   └── rag_metrics_report.md
├── run_app.py               # Root Entrypoint: Start Web Application Server
├── run_evaluation.py        # Root Entrypoint: Run Dual RAG Evaluations
├── requirements.txt         # Python dependencies
└── README.md                # Project documentation
```

---

## ⚡ Quick Start & Installation

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Configure Environment Variables
Copy the example environment file:
```bash
copy config\.env.example config\.env
```
Open `config\.env` and insert your API keys:
- `GROQ_API_KEY`: Your key from [console.groq.com](https://console.groq.com/)
- `TAVILY_API_KEY`: Your key from [tavily.com](https://tavily.com/)

---

## 🚀 Running the Web Application

Start the web application server:
```bash
python run_app.py
```
Open your browser and navigate to `http://localhost:8000` to interact with the MNIT Chatbot UI.

---

## 📊 Running the Dual Evaluation Suite

This project provides two distinct evaluation modules to measure RAG system performance across ROUGE-1, ROUGE-2, ROUGE-L, BLEU-1, BLEU-2, Keyword Match Score, and Answer Accuracy.

### Run Both Evaluations & Generate Charts (Recommended):
```bash
python run_evaluation.py --mode all
```

### Run Evaluation 1: Simple RAG (Local Vector Search Only):
```bash
python run_evaluation.py --mode simple
```

### Run Evaluation 2: Hybrid RAG (Local Vector Search + Live Web Search):
```bash
python run_evaluation.py --mode hybrid
```

### Generate Comparison Charts Only:
```bash
python run_evaluation.py --mode charts
```

Evaluation charts are saved in `evaluation/charts/` and CSV result logs are saved in `evaluation/results/`.
