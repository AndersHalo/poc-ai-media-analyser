# Installation & requirements

1. Install dependencies:
```bash
uv sync
```

# Configuration

The system supports **local models (Ollama) and cloud APIs (Gemini, OpenAI)**. Choose based on your needs.

## ENV variables

Create a `.env` file in the project root. Use `env.template` as reference:

```bash
cp env.template .env
```

Then configure your settings:

### Option 1: Use Ollama (Local Models)

**Requirements:**
- Ollama installed and running
- Models downloaded: `qwen3:8b` and `qwen3-embedding:8b`

**Configuration in `.env`:**
```bash
MODEL_PROVIDER=ollama
OLLAMA_LLM_MODEL=qwen3:8b
OLLAMA_EMBEDDING_MODEL=qwen3-embedding:8b
```

**Setup:**
```bash
# Start Ollama
ollama serve

# Pull models
ollama pull qwen3:8b
ollama pull qwen3-embedding:8b
```

### Option 2: Use Gemini (Google API)

**Requirements:**
- Google API Key from https://makersuite.google.com/app/apikey

**Configuration in `.env`:**
```bash
MODEL_PROVIDER=gemini
GOOGLE_API_KEY=your_api_key_here
GEMINI_LLM_MODEL=gemini-2.0-flash-exp
GEMINI_EMBEDDING_MODEL=models/text-embedding-004
```

### Option 3: Use OpenAI (Recommended for production)

**Requirements:**
- OpenAI API Key from https://platform.openai.com/api-keys

**Configuration in `.env`:**
```bash
MODEL_PROVIDER=openai
OPENAI_API_KEY=your_api_key_here
OPENAI_LLM_MODEL=gpt-4o-mini
OPENAI_EMBEDDING_MODEL=text-embedding-3-small
```

**Available OpenAI models:**
- `gpt-4o` - Most capable (expensive)
- `gpt-4o-mini` - **Recommended** (fast + cheap)
- `gpt-4-turbo` - Previous generation
- `gpt-3.5-turbo` - Cheaper, less capable

### Optional: Tavily Search API

For web search in Fandom and Analyst agents:

- **TAVILY_API_KEY** - Get from https://www.tavily.com

```bash
TAVILY_API_KEY=your_tavily_key_here
```

## Testing Configuration

Test your configuration before running agents:

```bash
.venv/bin/python test_config.py
```

This will verify:
- ✓ LLM is working
- ✓ Embeddings are working
- ✓ Structured output is working

# How to run it

Execute the agents on the following order. agent executable are under agt/{agent_name}

1. **script agent**
2. **post agent**
3. **fandom agent**
4. **analist agent**

## Script Agent

**Purpose:** Analyzes PDF scripts to extract places, characters, and generate summaries.

**How it works:**

1. Reads PDF files from `assets/scripts/`
2. Extracts text and creates embeddings for context retrieval
3. Extracts places (locations, scenes) with details like time of day, interior/exterior, characters involved, and plot descriptions
4. Extracts characters with personality, sentiments, physical description, clothing/style, and personal opinion
5. Generates a summary combining all extracted information

**Input:**

- **Location:** `assets/scripts/*.pdf`
- **Format:** PDF script files

**Output:**

- **Location:** `assets/scripts/output/{script_name}/`
- **Files:**
  - `places.json` - List of all places/locations with metadata
  - `characters.json` - List of all characters with detailed descriptions
  - `summary.json` - Script summary containing:
    - `summary` - Main plot and themes (3-4 sentences)
    - `sentiment` - Overall tone (e.g., "dramatic", "comedic")
    - `personality` - Script style and character (2-3 sentences)
    - `coreIdeas` - Array of 3-5 core themes
    - `opinion` - Analysis and opinion (2-3 sentences)

**Run:** `python agt/script-agt.py`

---

## Post Agent

**Purpose:** Analyzes Reddit posts and comments to extract sentiment, personality, summary, and opinion information.

**How it works:**

1. Reads JSON post files from `assets/posts/`
2. For each post, analyzes:
   - **Sentiment** - Overall sentiment (positive, negative, neutral, mixed, controversial)
   - **Personality** - Personality profile based on writing style and tone
   - **Summary** - Concise summary of post and comments
   - **Core Ideas** - Main themes (3-5 ideas)
   - **Opinion** - Balanced personal opinion on the topic
3. Generates individual analysis files for each post
4. Creates a combined summary of all posts

**Input:**

- **Location:** `assets/posts/*.json`
- **Format:** JSON files with Reddit post data containing:
  - `title`, `content`, `author`, `subreddit`
  - `comments` array with author, content, depth, score

**Output:**

- **Location:** `assets/posts/output/`
- **Files:**
  - `{post_name}_analysis.json` - Individual analysis for each post containing:
    - `summary` - Post summary
    - `sentiment` - Sentiment analysis
    - `personality` - Personality profile
    - `coreIdeas` - List of core ideas
    - `opinion` - Personal opinion
  - `posts_summary.json` - Combined summary of all posts

**Run:** `python agt/post-agt.py`

---

## Fandom Agent

**Purpose:** Analyzes JSON input files to identify entertainment assets and generate comprehensive fandom descriptions.

**How it works:**

1. Reads all JSON files from `assets/fandom/input/` (recursively)
2. Creates embeddings and vectorstore from all input files
3. Identifies the main entertainment asset (movie, TV show, book, game, etc.)
4. Searches the web (Tavily) for additional fandom information
5. Extracts:
   - **Identity** - Core values, symbols, self-identification
   - **Demographics** - Age ranges, geographical distribution, gender distribution
   - **Interests** - Main topics, favorite eras, popular characters, social media platforms
6. Generates a complete fandom description combining all extracted information

**Input:**

- **Location:** `assets/fandom/input/**/*.json`
- **Format:** JSON files (can be script analysis, post analysis, or other related data)
- **Note:** Processes all JSON files in the input directory recursively

**Output:**

- **Location:** `assets/fandom/output/`
- **Files:**
  - `fandom_summary.json` - Complete fandom description containing:
    - `name` - Fandom name
    - `franchise` - Franchise or series name
    - `personality` - Overall fandom personality (3-4 sentences)
    - `created_at` - Timestamp
    - `identity` - Core values, symbols, self-identification
    - `demographics` - Age ranges, geographical distribution, gender distribution
    - `interests` - Main topics, favorite eras, popular characters, social media

**Run:** `python agt/fandom-agt.py`

**Requirements:** Requires `TAVILY_API_KEY` in `.env` file for web search functionality

---

## Analyst Agent

**Purpose:** Analyzes TV/cinema show data (characters, places, plot, posts, fandom) to create a product catalog based on fandom interests and character/place analysis.

**How it works:**

1. Dynamically loads and identifies all JSON files from `assets/analyst/`
2. Identifies file types (characters, places, summary, posts_summary, fandom_summary)
3. Creates embeddings and vectorstore from all loaded data
4. Analyzes three categories:
   - **Characters** - Identifies products characters use/wear based on personality, style, sentiments
   - **Places** - Identifies items/things related to places based on atmosphere, mood, plot
   - **Fandom** - Identifies products that fit fandom interests based on demographics, public opinion, sentiment
5. Optionally searches the web (Tavily) to enhance product suggestions with URLs
6. Combines all product analyses into a final catalog

**Input:**

- **Location:** `assets/analyst/**/*.json`
- **Format:** JSON files containing:
  - Script analysis files (characters.json, places.json, summary.json)
  - Post analysis files (posts_summary.json, individual post analyses)
  - Fandom description (fandom_summary.json)
- **Note:** Automatically identifies file types and organizes data

**Output:**

- **Location:** `assets/analyst/output/`
- **Files:**
  - `product_analisis.json` - Product catalog with structure:
    ```json
    {
      "characters": [
        {
          "name": "Product name",
          "description": "Detailed description (2-3 sentences)",
          "why_it_was_choosen": "Explanation based on character analysis",
          "url": "Product URL (if found via web search)"
        }
      ],
      "places": [...],
      "fandom": [...]
    }
    ```

**Run:** `python agt/analyist-agt.py`

**Requirements:** Optional `TAVILY_API_KEY` in `.env` file for web search to find product URLs
