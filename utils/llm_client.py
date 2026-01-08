import os
from pathlib import Path
from dotenv import load_dotenv
from tenacity import retry, stop_after_attempt, wait_exponential

# Import individual SDKs
from groq import Groq
from google import genai
from openai import OpenAI

from .config_loader import get_default_temperature, get_default_max_tokens
from .router import pick_model

# Path-aware loading for .env
env_path = Path(__file__).parent.parent / ".env"
load_dotenv(dotenv_path=env_path)

class LLMClient:
    def __init__(self, provider: str, technique: str):
        self.provider = provider.lower()
        self.model = pick_model(self.provider, technique)
        
        # Initialize the specific provider
        if self.provider == "groq":
            self.client = Groq(api_key=os.getenv("GROQ_API_KEY"))
        elif self.provider == "google":
            self.client = genai.Client(api_key=os.getenv("GEMINI_API_KEY"))
        elif self.provider == "openai":
            self.client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
        else:
            raise ValueError(f"Unsupported provider: {self.provider}")

    # Added temperature and max_tokens to the signature
    @retry(stop=stop_after_attempt(3), wait=wait_exponential(multiplier=1, min=4, max=60))
    def chat(self, messages: list, task_type: str = "classification", temperature: float = None, max_tokens: int = None):
        """
        Executes a chat completion. 
        If temperature or max_tokens are provided, they override the config defaults.
        """
        # Determine defaults based on task_type from config_loader
        default_temp = get_default_temperature(task_type)
        default_max = get_default_max_tokens(task_type)

        # Use manual override if provided, otherwise use config default
        temp = temperature if temperature is not None else default_temp
        max_tok = max_tokens if max_tokens is not None else default_max

        # Provider-specific execution logic
        if self.provider == "groq" or self.provider == "openai":
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temp,
                max_tokens=max_tok
            )
            return {
                "text": response.choices[0].message.content.strip(),
                "usage": response.usage
            }

        elif self.provider == "google":
            # Gemini uses a different request structure
            prompt_content = messages[-1]["content"]
            response = self.client.models.generate_content(
                model=self.model,
                contents=prompt_content,
                config={'temperature': temp, 'max_output_tokens': max_tok}
            )
            return {
                "text": response.text.strip(),
                "usage": response.usage_metadata
            }