"""
Shared Base Class for RAG Pipelines
"""
import time

from config.settings import TOP_K_RETRIEVAL
from .embeddings import get_embeddings
from .llm import get_llm
from .vector_store import get_or_create_vector_store


class BaseRAG:
    """Common retrieval, formatting, and retry logic for RAG engines."""

    def __init__(self, vectorstore=None, llm=None):
        self.embeddings = get_embeddings() if vectorstore is None else None
        self.vectorstore = vectorstore or get_or_create_vector_store(self.embeddings)
        self.llm = llm or get_llm()

    @staticmethod
    def format_docs(docs) -> str:
        """Join retrieved document contents with blank lines."""
        return "\n\n".join(doc.page_content for doc in docs)

    @staticmethod
    def format_chat_history(chat_history: list | None, limit: int = 4) -> str:
        """Format recent chat history turns for prompt context."""
        if not chat_history:
            return ""
        lines = []
        for msg in chat_history[-limit:]:
            role = "User" if msg.get("role", "user") == "user" else "Assistant"
            lines.append(f"{role}: {msg.get('content', '')}")
        return "\n".join(lines) + "\n"

    @staticmethod
    def build_search_query(question: str, chat_history: list | None) -> str:
        """Expand short follow-up questions with context from the previous message."""
        if len(question.split()) < 5 and chat_history:
            last_msg = chat_history[-1].get("content", "")
            last_msg_snippet = " ".join(last_msg.split()[-30:])
            return f"{last_msg_snippet} User asks: {question}"
        return question

    def retrieve_local_docs(self, search_query: str, k: int = TOP_K_RETRIEVAL) -> list:
        """Retrieve top-k local documents from the vector store."""
        return self.vectorstore.similarity_search(search_query, k=k)

    def generate_with_retry(
        self, prompt_text: str, max_retries: int = 3, retry_delay: int = 5
    ) -> str:
        """Invoke the LLM with exponential/fixed backoff on rate-limit errors."""
        for attempt in range(max_retries):
            try:
                return self.llm.invoke(prompt_text)
            except Exception as err:
                is_rate_limit = "429" in str(err) or "rate limit" in str(err).lower()
                if is_rate_limit and attempt < max_retries - 1:
                    print(
                        f"Rate limit hit! Waiting {retry_delay} seconds "
                        f"(Attempt {attempt + 1}/{max_retries})..."
                    )
                    time.sleep(retry_delay)
                else:
                    raise
        return ""
