"""Fake collaborators so tests never touch the network."""
from services.ai_chatbot import LLMClient, LLMError


class FakeLLM(LLMClient):
    def __init__(self, answer="LLM ANSWER"):
        self.answer, self.calls = answer, []

    def generate(self, system_prompt, history, user_prompt):
        self.calls.append((system_prompt, list(history), user_prompt))
        return self.answer


class FailingLLM(LLMClient):
    def generate(self, system_prompt, history, user_prompt):
        raise LLMError("The AI model rate limit was reached.")


class FakeTavily:
    def __init__(self, results=None, raises=None):
        self.results = results if results is not None else [
            {"title": "Galaxy S24 Ultra", "url": "https://www.samsung.com/in/s24", "content": "Titanium frame, 200MP camera. Price ₹129,999."},
            {"title": "Random blog", "url": "https://blog.example.com/s24", "content": "I paid $50 for a case."},
        ]
        self.raises, self.calls = raises, 0

    def search(self, **kwargs):
        self.calls += 1
        if self.raises:
            raise self.raises
        return {"answer": "A flagship phone.", "results": self.results}
