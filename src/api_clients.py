import json
import logging
import os
from abc import ABC, abstractmethod
from typing import Any, Dict, List, Optional, Type, Union

import anthropic
import instructor
import openai
from dotenv import load_dotenv
from openai.types.chat import ChatCompletionMessageParam
from pydantic import BaseModel

# Configure logging
logger = logging.getLogger(__name__)

# Load environment variables
load_dotenv()


class APIConfigError(Exception):
    """Raised when there's an issue with API configuration."""

    pass


class APIResponseError(Exception):
    """Raised when there's an issue with API response."""

    pass


class ModelConfig:
    """Configuration for different model types and their parameters."""

    OPENAI_MODELS = {"gpt", "o"}
    ANTHROPIC_MODELS = {"claude"}

    # Model-specific configurations
    MODEL_CONFIGS = {"o3-mini-high": {"base_model": "o3-mini", "reasoning_effort": "high"}}

    @classmethod
    def get_model_type(cls, model: str) -> str:
        """Determine the model type based on the model name."""
        if any(model.startswith(m) for m in cls.OPENAI_MODELS):
            return "openai"
        elif any(model.startswith(m) for m in cls.ANTHROPIC_MODELS):
            return "anthropic"
        else:
            raise ValueError(f"Unsupported model: {model}")

    @classmethod
    def get_model_config(cls, model: str) -> Dict[str, Any]:
        """Get model-specific configuration."""
        return cls.MODEL_CONFIGS.get(model, {})


class BaseAPIClient(ABC):
    """Abstract base class for API clients."""

    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or self._get_api_key()
        if not self.api_key:
            raise APIConfigError(f"API key not found for {self.__class__.__name__}")

    @abstractmethod
    def _get_api_key(self) -> Optional[str]:
        """Get the API key from environment variables."""
        pass

    @abstractmethod
    def generate_structured_response(
        self,
        messages: List[ChatCompletionMessageParam],
        response_format: Union[Type[BaseModel], Dict[str, Any]],
        model: str,
    ) -> Dict[str, Any]:
        """Generate a structured response and return it as a dictionary."""
        pass


class OpenAIClient(BaseAPIClient):
    """OpenAI API client implementation."""

    def _get_api_key(self) -> Optional[str]:
        return os.getenv("OPENAI_API_KEY")

    def __init__(self, api_key: Optional[str] = None):
        super().__init__(api_key)
        self.client = openai.Client(api_key=self.api_key)

    def generate_structured_response(
        self,
        messages: List[ChatCompletionMessageParam],
        response_format: Union[Type[BaseModel], Dict[str, Any]],
        model: str,
    ) -> Dict[str, Any]:
        """Generate structured response using OpenAI API."""
        try:
            # Get model configuration
            model_config = ModelConfig.get_model_config(model)
            base_model = model_config.get("base_model", model)
            reasoning_effort = model_config.get("reasoning_effort")

            # Prepare API call parameters
            call_params = {"model": base_model, "messages": messages, "response_format": response_format}

            # Add reasoning_effort if specified
            if reasoning_effort:
                call_params["reasoning_effort"] = reasoning_effort

            # Make API call
            response = self.client.beta.chat.completions.parse(**call_params)

            # Extract and validate response
            raw_response = response.choices[0].message.parsed
            if raw_response is None:
                logger.warning("Received empty response from OpenAI API")
                return {}

            # Convert to dictionary
            if isinstance(raw_response, BaseModel):
                return json.loads(raw_response.model_dump_json())
            else:
                return raw_response

        except openai.APIError as e:
            logger.error(f"OpenAI API error: {e}")
            raise APIResponseError(f"OpenAI API error: {e}")
        except Exception as e:
            logger.error(f"Unexpected error in OpenAI client: {e}")
            raise APIResponseError(f"Unexpected error: {e}")


class AnthropicClient(BaseAPIClient):
    """Anthropic API client implementation."""

    def _get_api_key(self) -> Optional[str]:
        return os.getenv("ANTHROPIC_API_KEY")

    def __init__(self, api_key: Optional[str] = None):
        super().__init__(api_key)
        # Patch the Anthropic client with Instructor for structured outputs
        self.client = instructor.from_anthropic(anthropic.Anthropic(api_key=self.api_key))

    def generate_structured_response(
        self, messages: List[ChatCompletionMessageParam], response_format: Type[BaseModel], model: str
    ) -> Dict[str, Any]:
        """Generate structured response using Anthropic API."""
        try:

            # Use the patched client to generate structured output
            response = self.client.messages.create(
                model=model,
                max_tokens=4000,
                messages=messages,
                response_model=response_format,
            )

            # Validate response type
            if not isinstance(response, response_format):
                raise APIResponseError(f"Expected response of type {response_format}, got {type(response)}")

            # Convert to dictionary format
            return response.model_dump()

        except anthropic.APIError as e:
            logger.error(f"Anthropic API error: {e}")
            raise APIResponseError(f"Anthropic API error: {e}")
        except Exception as e:
            logger.error(f"Unexpected error in Anthropic client: {e}")
            raise APIResponseError(f"Unexpected error: {e}")


class APIClientFactory:
    """Factory class for creating API clients."""

    _clients: Dict[str, BaseAPIClient] = {}

    @classmethod
    def get_client(cls, model: str) -> BaseAPIClient:
        """Get or create an API client for the specified model."""
        model_type = ModelConfig.get_model_type(model)

        # Return cached client if available
        if model_type in cls._clients:
            return cls._clients[model_type]

        # Create new client
        if model_type == "openai":
            client = OpenAIClient()
        elif model_type == "anthropic":
            client = AnthropicClient()
        else:
            raise ValueError(f"Unsupported model type: {model_type}")

        # Cache the client
        cls._clients[model_type] = client
        return client


def get_api_client(model: str) -> BaseAPIClient:
    """Factory function to get the appropriate API client based on model name.

    Args:
        model: The model name to get a client for.

    Returns:
        An instance of the appropriate API client.

    Raises:
        ValueError: If the model is not supported.
        APIConfigError: If API configuration is missing.
    """
    try:
        return APIClientFactory.get_client(model)
    except Exception as e:
        logger.error(f"Failed to create API client for model {model}: {e}")
        raise
