"""
Configuration module for AI Agent system.
Supports both local Ollama models and cloud APIs (Gemini).
"""

import os
from typing import Any, Tuple

from dotenv import load_dotenv

# Load environment variables
load_dotenv()


class ModelConfig:
    """Configuration for LLM and embeddings models"""
    
    # Model provider selection
    MODEL_PROVIDER = os.getenv("MODEL_PROVIDER", "ollama").lower()  # "ollama", "gemini", or "openai"
    
    # Ollama settings
    OLLAMA_LLM_MODEL = os.getenv("OLLAMA_LLM_MODEL", "qwen3:8b")
    OLLAMA_EMBEDDING_MODEL = os.getenv("OLLAMA_EMBEDDING_MODEL", "qwen3-embedding:8b")
    
    # Gemini settings
    GEMINI_API_KEY = os.getenv("GOOGLE_API_KEY", "")
    GEMINI_LLM_MODEL = os.getenv("GEMINI_LLM_MODEL", "gemini-2.0-flash-exp")
    GEMINI_EMBEDDING_MODEL = os.getenv("GEMINI_EMBEDDING_MODEL", "models/text-embedding-004")
    
    # OpenAI settings
    OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
    OPENAI_LLM_MODEL = os.getenv("OPENAI_LLM_MODEL", "gpt-4o-mini")
    OPENAI_EMBEDDING_MODEL = os.getenv("OPENAI_EMBEDDING_MODEL", "text-embedding-3-small")
    
    # General settings
    TEMPERATURE = float(os.getenv("TEMPERATURE", "0.5"))
    TAVILY_API_KEY = os.getenv("TAVILY_API_KEY", "")
    
    @classmethod
    def validate(cls) -> Tuple[bool, str]:
        """Validate configuration"""
        if cls.MODEL_PROVIDER == "gemini":
            if not cls.GEMINI_API_KEY:
                return False, "GOOGLE_API_KEY is required when using Gemini provider"
        elif cls.MODEL_PROVIDER == "openai":
            if not cls.OPENAI_API_KEY:
                return False, "OPENAI_API_KEY is required when using OpenAI provider"
        elif cls.MODEL_PROVIDER not in ["ollama", "gemini", "openai"]:
            return False, f"Unknown MODEL_PROVIDER: {cls.MODEL_PROVIDER}. Use 'ollama', 'gemini', or 'openai'"
        
        return True, "Configuration is valid"


def get_llm(temperature: float = None) -> Any:
    """
    Get LLM instance based on configuration.
    
    Args:
        temperature: Override default temperature
    
    Returns:
        LLM instance (ChatOllama, ChatGoogleGenerativeAI, or ChatOpenAI)
    """
    temp = temperature if temperature is not None else ModelConfig.TEMPERATURE
    provider = ModelConfig.MODEL_PROVIDER
    
    if provider == "ollama":
        from langchain_ollama import ChatOllama
        
        llm = ChatOllama(
            model=ModelConfig.OLLAMA_LLM_MODEL,
            temperature=temp
        )
        print(f"  [Config] Using Ollama: {ModelConfig.OLLAMA_LLM_MODEL}")
        return llm
    
    elif provider == "gemini":
        from langchain_google_genai import ChatGoogleGenerativeAI
        
        llm = ChatGoogleGenerativeAI(
            model=ModelConfig.GEMINI_LLM_MODEL,
            temperature=temp,
            google_api_key=ModelConfig.GEMINI_API_KEY
        )
        print(f"  [Config] Using Gemini: {ModelConfig.GEMINI_LLM_MODEL}")
        return llm
    
    elif provider == "openai":
        from langchain_openai import ChatOpenAI
        
        llm = ChatOpenAI(
            model=ModelConfig.OPENAI_LLM_MODEL,
            temperature=temp,
            api_key=ModelConfig.OPENAI_API_KEY
        )
        print(f"  [Config] Using OpenAI: {ModelConfig.OPENAI_LLM_MODEL}")
        return llm
    
    else:
        raise ValueError(f"Unknown MODEL_PROVIDER: {provider}")


def get_embeddings() -> Any:
    """
    Get embeddings instance based on configuration.
    
    Returns:
        Embeddings instance (OllamaEmbeddings, GoogleGenerativeAIEmbeddings, or OpenAIEmbeddings)
    """
    provider = ModelConfig.MODEL_PROVIDER
    
    if provider == "ollama":
        from langchain_ollama import OllamaEmbeddings
        
        embeddings = OllamaEmbeddings(
            model=ModelConfig.OLLAMA_EMBEDDING_MODEL
        )
        print(f"  [Config] Using Ollama Embeddings: {ModelConfig.OLLAMA_EMBEDDING_MODEL}")
        return embeddings
    
    elif provider == "gemini":
        from langchain_google_genai import GoogleGenerativeAIEmbeddings
        
        embeddings = GoogleGenerativeAIEmbeddings(
            model=ModelConfig.GEMINI_EMBEDDING_MODEL,
            google_api_key=ModelConfig.GEMINI_API_KEY
        )
        print(f"  [Config] Using Gemini Embeddings: {ModelConfig.GEMINI_EMBEDDING_MODEL}")
        return embeddings
    
    elif provider == "openai":
        from langchain_openai import OpenAIEmbeddings
        
        embeddings = OpenAIEmbeddings(
            model=ModelConfig.OPENAI_EMBEDDING_MODEL,
            api_key=ModelConfig.OPENAI_API_KEY
        )
        print(f"  [Config] Using OpenAI Embeddings: {ModelConfig.OPENAI_EMBEDDING_MODEL}")
        return embeddings
    
    else:
        raise ValueError(f"Unknown MODEL_PROVIDER: {provider}")


def print_config_info():
    """Print current configuration information"""
    print("=" * 60)
    print("AI Agent Configuration")
    print("=" * 60)
    print(f"Model Provider: {ModelConfig.MODEL_PROVIDER.upper()}")
    
    if ModelConfig.MODEL_PROVIDER == "ollama":
        print(f"LLM Model: {ModelConfig.OLLAMA_LLM_MODEL}")
        print(f"Embedding Model: {ModelConfig.OLLAMA_EMBEDDING_MODEL}")
    elif ModelConfig.MODEL_PROVIDER == "gemini":
        print(f"LLM Model: {ModelConfig.GEMINI_LLM_MODEL}")
        print(f"Embedding Model: {ModelConfig.GEMINI_EMBEDDING_MODEL}")
        print(f"API Key: {'*' * 20}{ModelConfig.GEMINI_API_KEY[-4:] if ModelConfig.GEMINI_API_KEY else 'NOT SET'}")
    elif ModelConfig.MODEL_PROVIDER == "openai":
        print(f"LLM Model: {ModelConfig.OPENAI_LLM_MODEL}")
        print(f"Embedding Model: {ModelConfig.OPENAI_EMBEDDING_MODEL}")
        print(f"API Key: {'*' * 20}{ModelConfig.OPENAI_API_KEY[-4:] if ModelConfig.OPENAI_API_KEY else 'NOT SET'}")
    
    print(f"Temperature: {ModelConfig.TEMPERATURE}")
    print(f"Tavily API: {'Configured' if ModelConfig.TAVILY_API_KEY else 'Not configured'}")
    
    is_valid, message = ModelConfig.validate()
    print(f"Status: {'✓ Valid' if is_valid else '✗ Invalid - ' + message}")
    print("=" * 60 + "\n")

