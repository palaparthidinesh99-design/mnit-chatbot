"""
FastAPI Server Backend for MNIT Chatbot Application
"""
import os
import sys
import io
import asyncio
from typing import List, Dict, Any

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from config.settings import WEB_STATIC_DIR, GROQ_API_KEY
from src.rag.hybrid_rag import HybridRAG
from src.rag.direct_qa import get_direct_answer

if isinstance(sys.stdout, io.TextIOWrapper):
    try: sys.stdout.reconfigure(encoding='utf-8')
    except Exception: pass
if isinstance(sys.stderr, io.TextIOWrapper):
    try: sys.stderr.reconfigure(encoding='utf-8')
    except Exception: pass

app = FastAPI(title="MNIT Hybrid RAG API")
rag_engine: HybridRAG = None

@app.on_event("startup")
async def startup_event():
    global rag_engine
    print("Initializing MNIT Hybrid RAG Engine...")
    if not GROQ_API_KEY:
        print("Warning: GROQ_API_KEY is missing from environment.")
    
    rag_engine = HybridRAG()
    print("MNIT Hybrid RAG API Ready!")

class QueryRequest(BaseModel):
    question: str
    chat_history: List[Dict[str, Any]] = []

GREETING_RESPONSES = {
    "hi": "Hello! How can I help you today? Feel free to ask me anything about MNIT.",
    "hii": "Hello! How can I help you today? Feel free to ask me anything about MNIT.",
    "hiii": "Hello! How can I help you today? Feel free to ask me anything about MNIT.",
    "hello": "Hi there! I'm the Chatbot MNIT assistant. How can I assist you?",
    "hey": "Hey! How can I help you today?",
    "good morning": "Good morning! How can I assist you today?",
    "good afternoon": "Good afternoon! How can I help you?",
    "good evening": "Good evening! How can I help you?",
    "how are you": "I'm doing great, thank you for asking! How can I assist you today?",
    "what are you": "I'm Chatbot MNIT, an AI assistant built to answer questions about Malaviya National Institute of Technology (MNIT) Jaipur.",
    "who are you": "I'm Chatbot MNIT, your AI assistant for MNIT Jaipur. Ask me anything about the institute!",
    "thanks": "You're welcome! Let me know if you have any other questions.",
    "thank you": "You're welcome! Is there anything else I can help you with?",
    "bye": "Goodbye! Have a great day!",
    "ok": "Sure! Feel free to ask if you need anything else.",
    "okay": "Sure! Let me know if you have more questions.",
}

@app.post("/api/chat")
async def chat(request: QueryRequest):
    global rag_engine

    normalized = request.question.strip().lower().rstrip("!.,?")
    if normalized in GREETING_RESPONSES:
        return {"answer": GREETING_RESPONSES[normalized], "sources": []}

    direct_ans = get_direct_answer(request.question)
    if direct_ans:
        await asyncio.sleep(0.5)
        return {
            "answer": direct_ans,
            "sources": [{"id": 1, "source": "Direct Knowledge Base", "page": "N/A", "content": "Pre-defined institutional response."}]
        }

    if not rag_engine:
        return JSONResponse(status_code=500, content={"error": "RAG engine not initialized."})

    try:
        answer, source_docs = rag_engine.query(request.question, request.chat_history)
        
        if answer is None:
            return JSONResponse(status_code=500, content={"error": "Failed to generate answer."})

        sources = []
        for i, doc in enumerate(source_docs, 1):
            source_file = doc.metadata.get('source', 'Unknown')
            source_summary = os.path.basename(source_file) if isinstance(source_file, str) else source_file
            page = doc.metadata.get('page', 'N/A')
            snippet = doc.page_content[:200] + "..." if len(doc.page_content) > 200 else doc.page_content
            sources.append({
                "id": i,
                "source": source_summary,
                "page": page,
                "content": snippet
            })

        return {"answer": answer, "sources": sources}
    except Exception as e:
        return JSONResponse(status_code=500, content={"error": str(e)})

if os.path.exists(WEB_STATIC_DIR):
    app.mount("/", StaticFiles(directory=WEB_STATIC_DIR, html=True), name="static")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("src.web.app:app", host="0.0.0.0", port=8000, reload=True)
