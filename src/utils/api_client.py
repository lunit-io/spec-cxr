import os
from abc import ABC, abstractmethod
from typing import Any, Dict, List
from dotenv import load_dotenv
import json
import openai
import anthropic
import instructor  # new import for instructor integration

load_dotenv()

class BaseAPIClient(ABC):
    @abstractmethod
    def generate_structured_response(self, messages: List[Dict[str, str]], response_format: Any, model: str) -> Any:
        pass

class OpenAIClient(BaseAPIClient):
    def __init__(self):
        self.client = openai.Client(api_key=os.getenv("OPENAI_API_KEY"))

    def generate_structured_response(self, messages: List[Dict[str, str]], response_format: Any, model: str) -> Any:
        # if response_format is dict, use the OpenAI API directly
        if isinstance(response_format, dict):
            response = self.client.chat.completions.create(
                model=model,
                messages=messages,
                response_format=response_format
            )
            return response.choices[0].message.content
        
        if model.startswith("o3-mini-high"):
            reasoning_effort = "high"
            model = "o3-mini"
            response = self.client.beta.chat.completions.parse(
                model=model,
                messages=messages,
                response_format=response_format,
                reasoning_effort=reasoning_effort
            )
        else:
            response = self.client.beta.chat.completions.parse(
                model=model,
                messages=messages,
                response_format=response_format
            )
        return response.choices[0].message.parsed.model_dump_json()

class AnthropicClient(BaseAPIClient):
    def __init__(self):
        # Patch the Anthropic client with Instructor for structured outputs and prompt caching
        self.client = instructor.from_anthropic(anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY")))

    def generate_structured_response(self, messages: List[Dict[str, str]], response_format: Any, model: str) -> Any:
        # Use the patched client to generate structured output via the Instructor integration.
        response = self.client.messages.create(
            model=model,
            max_tokens=4000,
            messages=messages,
            response_model=response_format,
        )
        assert isinstance(response, response_format), f"Expected response of type {response_format}, got {type(response)}"
        return response  

def get_api_client(model: str) -> BaseAPIClient:
    """Factory function to get the appropriate API client based on model name."""
    openai_models = {'gpt', 'o'}
    anthropic_models = {'claude'}
    
    if any(model.startswith(m) for m in openai_models):
        return OpenAIClient()
    elif any(model.startswith(m) for m in anthropic_models):
        return AnthropicClient()
    else:
        raise ValueError(f"Unsupported model: {model}")
