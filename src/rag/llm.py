"""
Groq LLM Client Setup using the Groq REST API
"""
import requests
from config.settings import GROQ_API_KEY, LLM_MODEL

GROQ_CHAT_COMPLETIONS_URL = "https://api.groq.com/openai/v1/chat/completions"


class GroqLLM:
    """Lightweight Groq chat completions client using requests."""

    def __init__(
        self,
        api_key: str = GROQ_API_KEY,
        model_name: str = LLM_MODEL,
        temperature: float = 0.2,
        max_tokens: int = 1024,
        timeout: int = 60,
    ):
        self.api_key = api_key
        self.model_name = model_name
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.timeout = timeout

    def invoke(self, prompt: str) -> str:
        """Send a prompt to Groq Chat Completions API and return generated text."""
        if not self.api_key:
            raise ValueError("GROQ_API_KEY is not set.")

        response = requests.post(
            GROQ_CHAT_COMPLETIONS_URL,
            headers={
                "Authorization": f"Bearer {self.api_key}",
                "Content-Type": "application/json",
            },
            json={
                "model": self.model_name,
                "messages": [{"role": "user", "content": prompt}],
                "temperature": self.temperature,
                "max_tokens": self.max_tokens,
            },
            timeout=self.timeout,
        )
        if response.status_code == 429:
            raise RuntimeError(f"429 rate limit exceeded: {response.text}")
        if not response.ok:
            raise RuntimeError(f"Groq API error {response.status_code}: {response.text}")
        data = response.json()
        return data["choices"][0]["message"]["content"]


def get_llm() -> GroqLLM:
    """Initialize Groq LLM client."""
    if not GROQ_API_KEY:
        print("Warning: GROQ_API_KEY is not set.")

    print(f"Initializing LLM: {LLM_MODEL} via Groq API...")
    llm = GroqLLM(
        api_key=GROQ_API_KEY,
        model_name=LLM_MODEL,
        temperature=0.2,
        max_tokens=1024,
    )
    print("LLM initialized successfully.")
    return llm
