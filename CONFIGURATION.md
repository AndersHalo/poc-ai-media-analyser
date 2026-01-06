# Configuration Guide

## Overview

The AI Agent system now supports **three model providers**:

1. **Ollama** - Local models (free, requires local installation)
2. **Gemini** - Google API (cloud, requires API key)
3. **OpenAI** - OpenAI API (cloud, requires API key)

You can switch between providers simply by changing the `MODEL_PROVIDER` variable in your `.env` file.

---

## Quick Start

### 1. Choose Your Provider

Edit `.env` and set `MODEL_PROVIDER` to one of:
- `ollama` (local)
- `gemini` (Google cloud)
- `openai` (OpenAI cloud)

### 2. Test Configuration

```bash
.venv/bin/python test_config.py
```

This verifies:
- ✓ LLM is working
- ✓ Embeddings are working
- ✓ Structured output is working

### 3. Run Agents

```bash
.venv/bin/python agt/script-agt.py
.venv/bin/python agt/post-agt.py
.venv/bin/python agt/fandom-agt.py
.venv/bin/python agt/analyist-agt.py
```

---

## Provider Details

### Ollama (Local)

**Pros:**
- ✓ Free
- ✓ Private (runs locally)
- ✓ No API limits

**Cons:**
- ✗ Requires local installation
- ✗ Slower on CPU
- ✗ Limited model quality

**Setup:**
```bash
# Install Ollama from https://ollama.ai
ollama serve

# Download models
ollama pull qwen3:8b
ollama pull qwen3-embedding:8b
```

**Configuration:**
```bash
MODEL_PROVIDER=ollama
OLLAMA_LLM_MODEL=qwen3:8b
OLLAMA_EMBEDDING_MODEL=qwen3-embedding:8b
```

---

### Gemini (Google)

**Pros:**
- ✓ Fast
- ✓ Good quality
- ✓ Free tier available

**Cons:**
- ✗ Rate limits on free tier
- ✗ Requires API key
- ✗ Data sent to Google

**Setup:**
1. Get API key: https://makersuite.google.com/app/apikey
2. Configure billing (optional, for higher limits)

**Configuration:**
```bash
MODEL_PROVIDER=gemini
GOOGLE_API_KEY=your_key_here
GEMINI_LLM_MODEL=gemini-2.0-flash-exp
GEMINI_EMBEDDING_MODEL=models/text-embedding-004
```

**Available Models:**
- `gemini-2.0-flash-exp` - Experimental (free tier)
- `gemini-1.5-flash` - Fast + cheap
- `gemini-1.5-pro` - Highest quality (expensive)

---

### OpenAI (Recommended)

**Pros:**
- ✓ Best quality
- ✓ Reliable
- ✓ Great for structured output
- ✓ No daily limits with billing

**Cons:**
- ✗ Paid (requires credits)
- ✗ Data sent to OpenAI

**Setup:**
1. Get API key: https://platform.openai.com/api-keys
2. Add billing: https://platform.openai.com/settings/organization/billing

**Configuration:**
```bash
MODEL_PROVIDER=openai
OPENAI_API_KEY=your_key_here
OPENAI_LLM_MODEL=gpt-4o-mini
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
```

**Available Models:**
- `gpt-4o-mini` - **Recommended** (fast + cheap)
- `gpt-4o` - Most capable (expensive)
- `gpt-4-turbo` - Previous generation
- `gpt-3.5-turbo` - Cheaper, less capable

**Pricing (approximate):**
- `gpt-4o-mini`: $0.15 / 1M input tokens, $0.60 / 1M output tokens
- `gpt-4o`: $2.50 / 1M input tokens, $10.00 / 1M output tokens
- Embeddings: $0.02 / 1M tokens

---

## Configuration Files

### `.env` (Your Settings)

Main configuration file. Not committed to git (in `.gitignore`).

**Structure:**
```bash
# Provider selection
MODEL_PROVIDER=openai  # or ollama, gemini

# Ollama settings
OLLAMA_LLM_MODEL=qwen3:8b
OLLAMA_EMBEDDING_MODEL=qwen3-embedding:8b

# Gemini settings
GOOGLE_API_KEY=your_gemini_key
GEMINI_LLM_MODEL=gemini-2.0-flash-exp
GEMINI_EMBEDDING_MODEL=models/text-embedding-004

# OpenAI settings
OPENAI_API_KEY=your_openai_key
OPENAI_LLM_MODEL=gpt-4o-mini
OPENAI_EMBEDDING_MODEL=text-embedding-3-small

# General
TEMPERATURE=0.5
TAVILY_API_KEY=your_tavily_key  # optional
```

### `env.template` (Template)

Reference template showing all available options.

### `config.py` (Code)

Python module that:
- Reads `.env` variables
- Validates configuration
- Provides `get_llm()` and `get_embeddings()` functions
- Handles provider switching automatically

---

## Team Usage

### Scenario 1: Different Providers per Person

**Person A (uses OpenAI):**
```bash
# Their .env
MODEL_PROVIDER=openai
OPENAI_API_KEY=person_a_key
```

**Person B (uses Ollama):**
```bash
# Their .env
MODEL_PROVIDER=ollama
```

**Person C (uses Gemini):**
```bash
# Their .env
MODEL_PROVIDER=gemini
GOOGLE_API_KEY=person_c_key
```

### Scenario 2: Shared API Keys

Create a team `.env` file:
```bash
MODEL_PROVIDER=openai
OPENAI_API_KEY=team_shared_key
```

All team members use the same configuration.

---

## Advanced Configuration

### Temperature

Controls randomness (0.0 = deterministic, 1.0 = creative):

```bash
TEMPERATURE=0.3  # More consistent (recommended for analysis)
TEMPERATURE=0.5  # Balanced (default)
TEMPERATURE=0.7  # More creative
```

### Custom Models

Override default models:

**Ollama:**
```bash
OLLAMA_LLM_MODEL=llama3:8b
OLLAMA_EMBEDDING_MODEL=nomic-embed-text
```

**OpenAI:**
```bash
OPENAI_LLM_MODEL=gpt-4o
OPENAI_EMBEDDING_MODEL=text-embedding-3-large
```

---

## Troubleshooting

### Test Configuration
```bash
.venv/bin/python test_config.py
```

### Common Issues

**Error: "MODEL_PROVIDER not found"**
- Create `.env` file from `env.template`

**Error: "GOOGLE_API_KEY is required"**
- Add API key to `.env`
- Make sure `MODEL_PROVIDER=gemini`

**Error: "Quota exceeded"**
- Gemini: Wait 24h or enable billing
- OpenAI: Add credits to account

**Error: "Ollama not responding"**
- Start Ollama: `ollama serve`
- Check it's running: `ollama list`

**Error: "Model not found"**
- Ollama: Pull model: `ollama pull qwen3:8b`
- Check model name spelling in `.env`

---

## Migration Guide

### From Hardcoded Ollama to Config System

**Before:**
```python
from langchain_ollama import ChatOllama
llm = ChatOllama(model="qwen3:8b")
```

**After:**
```python
from config import get_llm
llm = get_llm()
```

The system automatically uses the provider from `.env`.

---

## Cost Estimation

### Example Workload
- 5 PDF scripts (50 pages each)
- 10 Reddit posts (with comments)
- 1 fandom analysis
- 1 product catalog

**Estimated Tokens:**
- Input: ~500K tokens
- Output: ~100K tokens

**Costs by Provider:**
- **Ollama**: Free
- **Gemini (free tier)**: May hit limits
- **OpenAI (gpt-4o-mini)**: ~$0.14

**Recommendation:** Start with OpenAI `gpt-4o-mini` for reliable results at low cost.

---

## Support

### Documentation
- Main README: `README.md`
- This guide: `CONFIGURATION.md`
- Template: `env.template`

### Scripts
- Test: `test_config.py`
- Setup: `setup_env.py`

### Issues

**Configuration not working?**
1. Run `test_config.py`
2. Check error messages
3. Verify API keys
4. Check provider status (downtime)

---

## Summary

✅ **3 providers supported:** Ollama, Gemini, OpenAI  
✅ **Easy switching:** Change one variable  
✅ **Team friendly:** Everyone uses their preferred provider  
✅ **Tested:** Run `test_config.py` before agents  
✅ **Documented:** This guide + code comments  

**Recommended setup:**
- Development: Ollama (free)
- Production: OpenAI `gpt-4o-mini` (best balance)
- Experimentation: Gemini (free tier)

