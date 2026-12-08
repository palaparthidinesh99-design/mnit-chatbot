"""
Workspace Root Entrypoint — Launch FastAPI Web Server
Usage:
    python run_app.py
"""
import uvicorn

if __name__ == "__main__":
    print("Starting MNIT Hybrid RAG Web Application Server on http://localhost:8000 ...")
    uvicorn.run("src.web.app:app", host="0.0.0.0", port=8000, reload=True)
