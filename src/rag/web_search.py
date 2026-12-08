"""
Tavily Web Search Integration for Hybrid RAG
"""
import requests
from config.settings import TAVILY_API_KEY

TAVILY_SEARCH_URL = "https://api.tavily.com/search"

# Preferred MNIT-focused domains for web search
PREFERRED_DOMAINS = [
    "mnit.ac.in",
    "nirfindia.org",
    "education.gov.in",
    "josaa.nic.in",
    "csab.nic.in"
]

def web_search_with_tavily(question: str) -> tuple[str, list]:
    """
    Perform a two-pass Tavily web search.
    Pass 1: Search restricted to preferred MNIT-related domains.
    Pass 2: If Pass 1 yields no results, retry with open web search (no domain restriction).
    Always returns results — never raises on empty context.
    """
    if not TAVILY_API_KEY:
        raise ValueError("TAVILY_API_KEY not configured.")

    def execute_search(restrict_domains: bool) -> list:
        payload = {
            "api_key": TAVILY_API_KEY,
            "query": f"MNIT Jaipur {question}",
            "search_depth": "advanced",
            "max_results": 5,
        }
        if restrict_domains:
            payload["include_domains"] = PREFERRED_DOMAINS

        label = "preferred domains" if restrict_domains else "open web"
        print(f"Tavily search ({label}) for: {question}")
        response = requests.post(TAVILY_SEARCH_URL, json=payload, timeout=30)
        response.raise_for_status()
        return response.json().get("results", [])

    # Pass 1: preferred domains
    raw_results = execute_search(restrict_domains=True)

    # Pass 2: fallback to open web if no results found
    if not raw_results:
        print("Tavily: no results from preferred domains — retrying with open web search.")
        raw_results = execute_search(restrict_domains=False)

    sources = []
    context_parts = []
    for i, r in enumerate(raw_results):
        title = r.get('title', 'N/A')
        url = r.get('url', 'N/A')
        content = r.get('content', '')
        context_parts.append(f"Source [{i+1}]: {title}\nURL: {url}\nContent: {content}")
        sources.append({"source": "Web Search (Tavily)", "page": url, "content": content})

    context = "\n\n".join(context_parts)
    return context, sources

def smart_web_search(question: str) -> tuple[str, list]:
    """Execute Tavily search with graceful error fallback. Always returns (context, sources)."""
    if TAVILY_API_KEY and TAVILY_API_KEY.strip():
        try:
            context, sources = web_search_with_tavily(question)
            if context.strip():
                print("Tavily web search succeeded.")
            else:
                print("Tavily web search returned no content.")
            return context, sources
        except Exception as e:
            print(f"Tavily web search failed: {e}")
            return "", []
    else:
        print("No TAVILY_API_KEY set — web search is disabled for this query.")
        return "", []
