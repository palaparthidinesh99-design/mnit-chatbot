"""
Simple (Baseline) RAG Engine — Pure Vector Store Retrieval + Groq LLM
"""
from .base import BaseRAG

SIMPLE_PROMPT_TEMPLATE = """You are Chatbot MNIT, an AI assistant for Malaviya National Institute of Technology (MNIT) Jaipur.
Answer the question strictly using the provided local institutional documents. If the local context does not contain enough information, politely state that you do not know.

Chat History:
{chat_history}

Local Documents Context:
{context}

Question: {question}

Answer: """


class SimpleRAG(BaseRAG):
    """
    Simple Baseline RAG Pipeline:
    Retrieves relevant document chunks exclusively from the local vector store (ChromaDB)
    and synthesizes answers using Groq LLM without external web search fallback.
    """

    def query(self, question: str, chat_history: list = None) -> tuple[str, list]:
        """Query Simple RAG pipeline and return (answer, retrieved_docs)."""
        formatted_history = self.format_chat_history(chat_history)
        search_query = self.build_search_query(question, chat_history)

        local_docs = self.retrieve_local_docs(search_query)
        context = self.format_docs(local_docs)

        prompt_text = SIMPLE_PROMPT_TEMPLATE.format(
            chat_history=formatted_history,
            context=context,
            question=question,
        )
        answer = self.generate_with_retry(prompt_text, max_retries=3, retry_delay=5)
        return answer, local_docs
