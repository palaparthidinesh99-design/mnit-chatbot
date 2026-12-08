"""
Hybrid RAG Engine — Local Vector Store + Tavily Web Search Fallback + Groq LLM
"""
from .base import BaseRAG
from .vector_store import Document
from .web_search import smart_web_search

HYBRID_PROMPT_TEMPLATE = """You are Chatbot MNIT, a helpful, conversational, and natural AI assistant for Malaviya National Institute of Technology (MNIT) Jaipur.
You must ONLY answer questions related to MNIT. If a question is not related to MNIT, politely decline to answer.

The context below has TWO sections:
1. --- LOCAL DOCUMENTS --- : Official, verified MNIT records. ALWAYS trust these first.
2. --- WEB SEARCH RESULTS --- : Internet search fallback. Only use these if LOCAL DOCUMENTS do not contain the answer.

CRITICAL RULE: If LOCAL DOCUMENTS contain specific numbers, statistics, or facts, use those values EXACTLY as they appear in the LOCAL DOCUMENTS. NEVER override local data with web search data.

Guidelines:
1. Speak naturally and conversationally directly to the user as your own knowledge.
2. Directly answer the question. Do NOT repeat the question or restate context verbatim.
3. NEVER use meta-phrases like "Based on local documents" or "According to web search".
4. Format statistics or multi-part answers cleanly using bullet points or markdown tables.
5. If you don't know the answer based on context, state that you don't know. Do NOT make up facts.

Chat History:
{chat_history}

Context:
{context}

Question: {question}

Answer: """


class HybridRAG(BaseRAG):
    """
    Hybrid RAG Pipeline:
    Combines local ChromaDB vector search with live web search fallback (Tavily)
    to provide comprehensive, up-to-date answers for MNIT Jaipur.
    """

    def query(self, question: str, chat_history: list = None) -> tuple[str, list]:
        """Query Hybrid RAG pipeline and return (answer, retrieved_docs)."""
        formatted_history = self.format_chat_history(chat_history)
        search_query = self.build_search_query(question, chat_history)

        # 1. Retrieve local docs
        local_docs = self.retrieve_local_docs(search_query)
        local_context = self.format_docs(local_docs)

        # 2. Retrieve web context fallback
        web_context, web_sources = smart_web_search(question)

        # 3. Combine contexts
        combined_context = (
            f"--- LOCAL DOCUMENTS ---\n{local_context}\n\n"
            f"--- WEB SEARCH RESULTS ---\n{web_context}"
        )

        # 4. Generate answer with retry logic
        prompt_text = HYBRID_PROMPT_TEMPLATE.format(
            chat_history=formatted_history,
            context=combined_context,
            question=question,
        )
        answer = self.generate_with_retry(prompt_text, max_retries=3, retry_delay=10)

        # 5. Combine sources for UI return
        all_docs = list(local_docs)
        for ws in web_sources:
            all_docs.append(
                Document(
                    metadata={"source": ws["source"], "page": ws["page"]},
                    page_content=ws["content"],
                )
            )

        return answer, all_docs
