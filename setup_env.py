#!/usr/bin/env python3
"""
Setup script to create .env file with proper configuration.
Run this script to configure your AI Agent environment.
"""

import os
from pathlib import Path


def create_env_file():
    """Interactive script to create .env file"""
    project_root = Path(__file__).parent
    env_file = project_root / ".env"
    
    print("=" * 70)
    print("AI Agent Environment Setup")
    print("=" * 70)
    print()
    
    # Check if .env already exists
    if env_file.exists():
        response = input("⚠️  .env file already exists. Overwrite? (y/N): ").strip().lower()
        if response != 'y':
            print("Setup cancelled.")
            return
        print()
    
    # Ask about model provider
    print("1. Choose your model provider:")
    print("   [1] Ollama (local models - qwen3:8b)")
    print("   [2] Gemini (Google API - gemini-2.0-flash-exp)")
    print("   [3] OpenAI (OpenAI API - gpt-4o-mini)")
    print()
    
    provider_choice = input("Enter choice (1, 2, or 3): ").strip()
    
    config = {}
    
    if provider_choice == "1":
        # Ollama configuration
        config["MODEL_PROVIDER"] = "ollama"
        config["OLLAMA_LLM_MODEL"] = "qwen3:8b"
        config["OLLAMA_EMBEDDING_MODEL"] = "qwen3-embedding:8b"
        config["GOOGLE_API_KEY"] = ""
        config["GEMINI_LLM_MODEL"] = "gemini-2.0-flash-exp"
        config["GEMINI_EMBEDDING_MODEL"] = "models/text-embedding-004"
        config["OPENAI_API_KEY"] = ""
        config["OPENAI_LLM_MODEL"] = "gpt-4o-mini"
        config["OPENAI_EMBEDDING_MODEL"] = "text-embedding-3-small"
        
        print()
        print("✓ Configured for Ollama")
        print()
        print("⚠️  Make sure Ollama is running and models are downloaded:")
        print("   ollama serve")
        print("   ollama pull qwen3:8b")
        print("   ollama pull qwen3-embedding:8b")
        print()
        
    elif provider_choice == "2":
        # Gemini configuration
        config["MODEL_PROVIDER"] = "gemini"
        config["OLLAMA_LLM_MODEL"] = "qwen3:8b"
        config["OLLAMA_EMBEDDING_MODEL"] = "qwen3-embedding:8b"
        config["OPENAI_API_KEY"] = ""
        config["OPENAI_LLM_MODEL"] = "gpt-4o-mini"
        config["OPENAI_EMBEDDING_MODEL"] = "text-embedding-3-small"
        
        print()
        api_key = input("Enter your Google API Key: ").strip()
        if not api_key:
            print("❌ API Key is required for Gemini")
            return
        
        config["GOOGLE_API_KEY"] = api_key
        
        print()
        print("Choose Gemini model:")
        print("   [1] gemini-2.0-flash-exp (recommended: experimental)")
        print("   [2] gemini-1.5-flash (fast + cheap)")
        print("   [3] gemini-1.5-pro (highest quality)")
        print()
        
        model_choice = input("Enter choice (1, 2, or 3) [1]: ").strip() or "1"
        
        model_map = {
            "1": "gemini-2.0-flash-exp",
            "2": "gemini-1.5-flash",
            "3": "gemini-1.5-pro"
        }
        
        config["GEMINI_LLM_MODEL"] = model_map.get(model_choice, "gemini-2.0-flash-exp")
        config["GEMINI_EMBEDDING_MODEL"] = "models/text-embedding-004"
        
        print()
        print(f"✓ Configured for Gemini ({config['GEMINI_LLM_MODEL']})")
        print()
        
    elif provider_choice == "3":
        # OpenAI configuration
        config["MODEL_PROVIDER"] = "openai"
        config["OLLAMA_LLM_MODEL"] = "qwen3:8b"
        config["OLLAMA_EMBEDDING_MODEL"] = "qwen3-embedding:8b"
        config["GOOGLE_API_KEY"] = ""
        config["GEMINI_LLM_MODEL"] = "gemini-2.0-flash-exp"
        config["GEMINI_EMBEDDING_MODEL"] = "models/text-embedding-004"
        
        print()
        api_key = input("Enter your OpenAI API Key: ").strip()
        if not api_key:
            print("❌ API Key is required for OpenAI")
            return
        
        config["OPENAI_API_KEY"] = api_key
        
        print()
        print("Choose OpenAI model:")
        print("   [1] gpt-4o-mini (recommended: fast + cheap)")
        print("   [2] gpt-4o (most capable, expensive)")
        print("   [3] gpt-4-turbo (previous generation)")
        print("   [4] gpt-3.5-turbo (cheaper, less capable)")
        print()
        
        model_choice = input("Enter choice (1, 2, 3, or 4) [1]: ").strip() or "1"
        
        model_map = {
            "1": "gpt-4o-mini",
            "2": "gpt-4o",
            "3": "gpt-4-turbo",
            "4": "gpt-3.5-turbo"
        }
        
        config["OPENAI_LLM_MODEL"] = model_map.get(model_choice, "gpt-4o-mini")
        config["OPENAI_EMBEDDING_MODEL"] = "text-embedding-3-small"
        
        print()
        print(f"✓ Configured for OpenAI ({config['OPENAI_LLM_MODEL']})")
        print()
        
    else:
        print("❌ Invalid choice")
        return
    
    # Temperature setting
    print()
    temp = input("Temperature (0.0-1.0) [0.5]: ").strip() or "0.5"
    try:
        temp_float = float(temp)
        if 0.0 <= temp_float <= 1.0:
            config["TEMPERATURE"] = temp
        else:
            print("⚠️  Invalid temperature, using default 0.5")
            config["TEMPERATURE"] = "0.5"
    except:
        print("⚠️  Invalid temperature, using default 0.5")
        config["TEMPERATURE"] = "0.5"
    
    # Tavily API Key (optional)
    print()
    print("Optional: Tavily API Key (for web search)")
    print("Get it from: https://www.tavily.com")
    tavily_key = input("Enter Tavily API Key (or press Enter to skip): ").strip()
    config["TAVILY_API_KEY"] = tavily_key
    
    # Write .env file
    env_content = f"""# =============================================================================
# AI Agent Configuration
# Generated by setup_env.py
# =============================================================================

# -----------------------------------------------------------------------------
# Model Provider Selection
# -----------------------------------------------------------------------------
MODEL_PROVIDER={config['MODEL_PROVIDER']}

# -----------------------------------------------------------------------------
# Ollama Configuration (for local models)
# -----------------------------------------------------------------------------
OLLAMA_LLM_MODEL={config['OLLAMA_LLM_MODEL']}
OLLAMA_EMBEDDING_MODEL={config['OLLAMA_EMBEDDING_MODEL']}

# -----------------------------------------------------------------------------
# Gemini Configuration (for Google API)
# -----------------------------------------------------------------------------
GOOGLE_API_KEY={config['GOOGLE_API_KEY']}
GEMINI_LLM_MODEL={config['GEMINI_LLM_MODEL']}
GEMINI_EMBEDDING_MODEL={config['GEMINI_EMBEDDING_MODEL']}

# -----------------------------------------------------------------------------
# OpenAI Configuration (for OpenAI API)
# -----------------------------------------------------------------------------
OPENAI_API_KEY={config['OPENAI_API_KEY']}
OPENAI_LLM_MODEL={config['OPENAI_LLM_MODEL']}
OPENAI_EMBEDDING_MODEL={config['OPENAI_EMBEDDING_MODEL']}

# -----------------------------------------------------------------------------
# General Configuration
# -----------------------------------------------------------------------------
TEMPERATURE={config['TEMPERATURE']}

# -----------------------------------------------------------------------------
# Tavily Search API (optional)
# -----------------------------------------------------------------------------
TAVILY_API_KEY={config['TAVILY_API_KEY']}
"""
    
    with open(env_file, 'w') as f:
        f.write(env_content)
    
    print()
    print("=" * 70)
    print("✓ Configuration saved to .env")
    print("=" * 70)
    print()
    print("You can now run the agents:")
    print("  python agt/script-agt.py")
    print("  python agt/post-agt.py")
    print("  python agt/fandom-agt.py")
    print("  python agt/analyist-agt.py")
    print()


if __name__ == "__main__":
    try:
        create_env_file()
    except KeyboardInterrupt:
        print("\n\nSetup cancelled.")
    except Exception as e:
        print(f"\n❌ Error: {e}")

