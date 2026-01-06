"""
Analyst Agent - LangGraph Workflow
Analyzes TV/cinema show data (characters, places, plot, posts, fandom) to create a product catalog
based on fandom interests and character/place analysis.
"""

import json
import os
import sys
from pathlib import Path
from typing import TypedDict, Annotated, Sequence, List, Dict, Any, Optional
from operator import add
from datetime import datetime

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_tavily import TavilySearch
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from dotenv import load_dotenv
from pydantic import BaseModel, Field

# Add parent directory to path to import config
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import get_llm, get_embeddings, print_config_info

# Load environment variables
load_dotenv()

# Initialize LLM and embeddings using configuration
llm = get_llm(temperature=0.5)
embeddings = get_embeddings()

# Initialize Tavily search tool for internet product search (if API key is available)
tavily_search = None
try:
    if os.getenv("TAVILY_API_KEY"):
        tavily_search = TavilySearch(max_results=5)
        print("  [Info] Tavily search initialized")
    else:
        print("  [Warning] TAVILY_API_KEY not found. Internet search will be disabled.")
except Exception as e:
    print(f"  [Warning] Failed to initialize Tavily search: {e}")
    tavily_search = None


# Pydantic models for structured output
class ProductCategory(BaseModel):
    """A product category for the catalog"""
    category: str = Field(description="Product category name (e.g., 'cup', 'tshirt', 'pants', 'poster', 'collectible')")
    description: str = Field(description="Why this category is relevant based on the analysis (2-3 sentences)")
    context: str = Field(description="Specific context from characters, places, plot, sentiment, or fandom that supports this category")


class ProductCategoryList(BaseModel):
    """List of product categories"""
    categories: List[ProductCategory] = Field(description="List of product categories that would appeal to the fandom")


class Product(BaseModel):
    """A product for the fandom catalog"""
    name: str = Field(description="Product name that would appeal to the fandom")
    description: str = Field(description="Detailed description of the product (2-3 sentences)")
    why_it_was_choosen: str = Field(description="Explanation of why this product was chosen based on character analysis, places, plot, sentiment, fandom interests, and public opinion (2-3 sentences)")
    url: str = Field(description="URL to the product (from internet search results)")


class ProductCatalog(BaseModel):
    """Product catalog for the fandom"""
    products: List[Product] = Field(description="List of products that would appeal to the fandom based on all analysis")


class CharacterProducts(BaseModel):
    """Products based on character analysis"""
    products: List[Product] = Field(description="List of products based on character analysis")


class PlaceProducts(BaseModel):
    """Products based on place analysis"""
    products: List[Product] = Field(description="List of products based on place analysis")


class FandomProducts(BaseModel):
    """Products based on fandom and post analysis"""
    products: List[Product] = Field(description="List of products based on fandom and post analysis")


class FileIdentification(BaseModel):
    """Identification of what a file contains"""
    file_type: str = Field(description="Type of file: 'characters', 'places', 'summary', 'posts_summary', 'fandom_summary', 'post_analysis', or 'unknown'")
    content_summary: str = Field(description="Brief summary of what this file contains (1-2 sentences)")


class AnalystState(TypedDict):
    """State for the analyst workflow"""
    input_dir: str  # Base input directory path
    asset_name: str  # Asset name (subdirectory in assets/analyst)
    loaded_files: Dict[str, Any]  # All loaded files with their paths as keys
    file_identifications: Dict[str, Dict[str, str]]  # File identifications by path
    script_characters: List[Dict[str, Any]]  # Characters data from script
    script_places: List[Dict[str, Any]]  # Places data from script
    script_summary: Dict[str, Any]  # Summary data from script
    posts_summary: Dict[str, Any]  # Posts summary data
    fandom_data: Dict[str, Any]  # Fandom description data
    messages: Annotated[Sequence[BaseMessage], add_messages]
    vectorstore: Any  # InMemoryVectorStore
    product_categories: List[Dict[str, Any]]  # Product categories (Python data structure)
    search_results_by_category: Dict[str, List[Dict[str, Any]]]  # Internet search results by category
    character_products: List[Dict[str, Any]]  # Products from character analysis (Python data structure)
    place_products: List[Dict[str, Any]]  # Products from place analysis (Python data structure)
    fandom_products: List[Dict[str, Any]]  # Products from fandom/post analysis (Python data structure)
    product_catalog: Dict[str, List[Dict[str, Any]]]  # Final product catalog with structure {characters:[], places:[], fandom:[]}
    current_node: str
    output_dir: str  # Output directory path


def read_json_file(file_path: Path) -> dict:
    """Read JSON input file"""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        raise Exception(f"Error reading JSON file {file_path}: {e}")


def create_vectorstore_from_data(data_dict: Dict[str, Any]) -> InMemoryVectorStore:
    """Create a vectorstore from input data using embeddings"""
    print("  [Node] Creating embeddings and vectorstore...")
    
    # Convert all data to text for embedding
    text_content = json.dumps(data_dict, indent=2)
    
    # Split text into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
    )
    chunks = text_splitter.split_text(text_content)
    
    # Create vectorstore
    vectorstore = InMemoryVectorStore.from_texts(chunks, embeddings)
    
    return vectorstore


def get_relevant_context(vectorstore: InMemoryVectorStore, query: str, k: int = 5) -> str:
    """Retrieve relevant context from vectorstore for a query"""
    if vectorstore is None:
        return ""
    
    try:
        docs = vectorstore.similarity_search(query, k=k)
        context = "\n\n".join([doc.page_content for doc in docs])
        return context
    except Exception as e:
        print(f"  [Warning] Error retrieving context: {e}")
        return ""


def identify_file_type(file_path: Path, file_content: Dict[str, Any]) -> Dict[str, str]:
    """Use LLM to identify what type of file this is"""
    print(f"  [Step] Identifying file type: {file_path.name}")
    
    # Convert file content to text for analysis
    content_preview = json.dumps(file_content, indent=2)[:2000]  # Limit preview size
    
    structured_llm = llm.with_structured_output(FileIdentification)
    
    prompt = f"""Analyze this JSON file and identify what type of data it contains.

File name: {file_path.name}
File content preview:
{content_preview}

Identify:
- file_type: One of 'characters', 'places', 'summary', 'posts_summary', 'fandom_summary', 'post_analysis', or 'unknown'
- content_summary: Brief summary of what this file contains (1-2 sentences)

Consider the structure and content to determine the file type:
- 'characters': Contains character data with names, personalities, descriptions
- 'places': Contains location/place data with names, descriptions, atmosphere
- 'summary': Contains script/series summary with plot, sentiment, themes
- 'posts_summary': Contains summary of social media posts with sentiment, opinion
- 'fandom_summary': Contains fandom description with identity, interests, demographics
- 'post_analysis': Contains analysis of individual posts
- 'unknown': Cannot determine the type"""
    
    try:
        result = structured_llm.invoke(prompt)
        identification = {
            "file_type": result.file_type,
            "content_summary": result.content_summary
        }
        print(f"    ✓ Identified as: {result.file_type}")
        return identification
    except Exception as e:
        print(f"    [Warning] Failed to identify file type: {e}")
        return {"file_type": "unknown", "content_summary": f"Could not identify: {e}"}


def load_all_files_dynamically(state: AnalystState) -> AnalystState:
    """Dynamically load all JSON files from input directory and identify them"""
    print("  [Node] Loading all files dynamically...")
    
    input_dir = Path(state.get("input_dir", ""))
    asset_name = state.get("asset_name", "")
    
    if not input_dir:
        print("  [Error] Missing input_dir in state")
        return state
    
    # Construct base path
    if asset_name:
        base_path = input_dir / asset_name
    else:
        base_path = input_dir
    
    if not base_path.exists():
        print(f"  [Error] Input directory does not exist: {base_path}")
        return state
    
    # Find all JSON files recursively
    json_files = list(base_path.rglob("*.json"))
    
    if not json_files:
        print(f"  [Warning] No JSON files found in {base_path}")
        return state
    
    print(f"  [Step] Found {len(json_files)} JSON file(s)")
    
    loaded_files = {}
    file_identifications = {}
    script_characters = []
    script_places = []
    script_summary = {}
    posts_summary = {}
    fandom_data = {}
    
    # Load and identify each file
    for file_path in json_files:
        try:
            file_content = read_json_file(file_path)
            file_key = str(file_path.relative_to(base_path))
            loaded_files[file_key] = file_content
            
            # Identify file type using LLM
            identification = identify_file_type(file_path, file_content)
            file_identifications[file_key] = identification
            
            # Organize files by type
            file_type = identification["file_type"]
            
            if file_type == "characters":
                if isinstance(file_content, list):
                    script_characters.extend(file_content)
                else:
                    script_characters.append(file_content)
            elif file_type == "places":
                if isinstance(file_content, list):
                    script_places.extend(file_content)
                else:
                    script_places.append(file_content)
            elif file_type == "summary":
                script_summary = file_content
            elif file_type == "posts_summary":
                posts_summary = file_content
            elif file_type == "fandom_summary":
                fandom_data = file_content
            elif file_type == "post_analysis":
                # Store individual post analyses
                if "post_analyses" not in state:
                    pass  # Could store these if needed
            
            print(f"    ✓ Loaded: {file_key} ({file_type})")
            
        except Exception as e:
            print(f"    [Error] Failed to load {file_path}: {e}")
    
    # Combine all data for vectorstore
    combined_data = {
        "script_characters": script_characters,
        "script_places": script_places,
        "script_summary": script_summary,
        "posts_summary": posts_summary,
        "fandom_data": fandom_data,
        "loaded_files": {k: json.dumps(v, indent=2)[:1000] for k, v in loaded_files.items()}
    }
    
    # Create vectorstore from all data
    vectorstore = create_vectorstore_from_data(combined_data)
    print(f"  ✓ Vectorstore created from {len(loaded_files)} files")
    
    return {
        **state,
        "loaded_files": loaded_files,
        "file_identifications": file_identifications,
        "script_characters": script_characters,
        "script_places": script_places,
        "script_summary": script_summary,
        "posts_summary": posts_summary,
        "fandom_data": fandom_data,
        "vectorstore": vectorstore,
        "current_node": "load_files"
    }


def analyze_characters(state: AnalystState) -> AnalystState:
    """Analyze characters to identify products they use and suggest products based on character traits"""
    print("  [Node] Analyzing characters for products...")
    
    script_characters = state.get("script_characters", [])
    script_summary = state.get("script_summary", {})
    vectorstore = state.get("vectorstore")
    messages = list(state.get("messages", []))
    
    if not script_characters:
        print("  [Warning] No characters data found")
        return {
            **state,
            "character_products": [],
            "current_node": "analyze_characters"
        }
    
    # Get relevant context for characters
    context_query = "characters personality looking physical description sentiments context"
    context = get_relevant_context(vectorstore, context_query, k=15)
    
    # Prepare character data
    characters_info = json.dumps(script_characters[:20], indent=2) if script_characters else "No characters data"
    script_info = json.dumps(script_summary, indent=2) if script_summary else "No script summary"
    
    # Use structured output LLM
    structured_llm = llm.with_structured_output(CharacterProducts)
    
    prompt = f"""You are analyzing TV/cinema show characters to identify products that would appeal to the fandom based on these characters.

CHARACTERS DATA:
{characters_info[:4000]}

SCRIPT SUMMARY:
{script_info[:2000]}

RELEVANT CONTEXT:
{context[:2000] if context else "No additional context"}

For each character, analyze:
1. **Products they use**: What items, clothing, accessories, or objects are mentioned or implied in their description?
2. **Character traits**: Personality, sentiments, physical appearance, "looking" (style/clothing), context
3. **Web search enhancement**: Use web search to complement character descriptions and find relevant products

Based on this analysis, suggest products that fans would want to buy because they relate to these characters. Consider:
- Products that characters use or wear
- Products that match character personality and style
- Products that reflect character sentiments and context
- Products that fans would buy to connect with or emulate characters

Each product must include:
- name: Product name
- description: Detailed description (2-3 sentences)
- why_it_was_choosen: Explanation referencing specific character traits, looking, sentiments, personality, or context (2-3 sentences)
- url: URL to the product (use web search results when available)

Generate 5-15 diverse products based on character analysis."""
    
    try:
        result = structured_llm.invoke(prompt)
        products = result.products if hasattr(result, 'products') else []
        
        # Convert Pydantic models to dicts for state storage
        character_products = [product.model_dump() for product in products]
        
        # Enhance with web search if available
        if tavily_search and character_products:
            print("  [Step] Enhancing character products with web search...")
            for product in character_products[:5]:  # Search for top 5 products
                product_name = product.get("name", "")
                if product_name:
                    try:
                        search_query = f"{product_name} merchandise fan product"
                        search_response = tavily_search.invoke(search_query)
                        search_results = search_response.get("results", []) if isinstance(search_response, dict) else []
                        if search_results and search_results[0].get("url"):
                            product["url"] = search_results[0].get("url")
                            print(f"    ✓ Found URL for {product_name}")
                    except Exception as e:
                        print(f"    [Warning] Search failed for {product_name}: {e}")
        
        response_msg = HumanMessage(content=f"Analyzed {len(script_characters)} characters and generated {len(character_products)} products")
        messages.append(response_msg)
        
        print(f"  [OK] Generated {len(character_products)} character-based products")
        
    except Exception as e:
        print(f"  [Error] Failed to analyze characters: {e}")
        import traceback
        traceback.print_exc()
        character_products = []
    
    return {
        **state,
        "messages": messages,
        "character_products": character_products,
        "current_node": "analyze_characters"
    }


def analyze_places(state: AnalystState) -> AnalystState:
    """Analyze places to identify items/things fandom can buy"""
    print("  [Node] Analyzing places for products...")
    
    script_places = state.get("script_places", [])
    script_summary = state.get("script_summary", {})
    vectorstore = state.get("vectorstore")
    messages = list(state.get("messages", []))
    
    if not script_places:
        print("  [Warning] No places data found")
        return {
            **state,
            "place_products": [],
            "current_node": "analyze_places"
        }
    
    # Get relevant context for places
    context_query = "places atmosphere mood location items things objects"
    context = get_relevant_context(vectorstore, context_query, k=15)
    
    # Prepare place data
    places_info = json.dumps(script_places[:20], indent=2) if script_places else "No places data"
    script_info = json.dumps(script_summary, indent=2) if script_summary else "No script summary"
    
    # Use structured output LLM
    structured_llm = llm.with_structured_output(PlaceProducts)
    
    prompt = f"""You are analyzing TV/cinema show places/locations to identify products that would appeal to the fandom based on these places.

PLACES DATA:
{places_info[:4000]}

SCRIPT SUMMARY:
{script_info[:2000]}

RELEVANT CONTEXT:
{context[:2000] if context else "No additional context"}

For each place, analyze:
1. **Items/things in the place**: What objects, items, decorations, or things are mentioned or implied?
2. **Place atmosphere**: Mood, atmosphere, style, aesthetic
3. **Web search enhancement**: Use web search to find more information about the place and suggest relevant products

Based on this analysis, suggest products that fans would want to buy because they relate to these places. Consider:
- Items that appear in or are associated with these places
- Products that capture the atmosphere and mood of places
- Decorative items, collectibles, or memorabilia related to places
- Products that fans would buy to recreate or remember these places

Each product must include:
- name: Product name
- description: Detailed description (2-3 sentences)
- why_it_was_choosen: Explanation referencing specific place details, atmosphere, mood, or items (2-3 sentences)
- url: URL to the product (use web search results when available)

Generate 5-15 diverse products based on place analysis."""
    
    try:
        result = structured_llm.invoke(prompt)
        products = result.products if hasattr(result, 'products') else []
        
        # Convert Pydantic models to dicts for state storage
        place_products = [product.model_dump() for product in products]
        
        # Enhance with web search if available
        if tavily_search and place_products:
            print("  [Step] Enhancing place products with web search...")
            for product in place_products[:5]:  # Search for top 5 products
                product_name = product.get("name", "")
                if product_name:
                    try:
                        search_query = f"{product_name} merchandise fan product"
                        search_response = tavily_search.invoke(search_query)
                        search_results = search_response.get("results", []) if isinstance(search_response, dict) else []
                        if search_results and search_results[0].get("url"):
                            product["url"] = search_results[0].get("url")
                            print(f"    ✓ Found URL for {product_name}")
                    except Exception as e:
                        print(f"    [Warning] Search failed for {product_name}: {e}")
        
        response_msg = HumanMessage(content=f"Analyzed {len(script_places)} places and generated {len(place_products)} products")
        messages.append(response_msg)
        
        print(f"  [OK] Generated {len(place_products)} place-based products")
        
    except Exception as e:
        print(f"  [Error] Failed to analyze places: {e}")
        import traceback
        traceback.print_exc()
        place_products = []
    
    return {
        **state,
        "messages": messages,
        "place_products": place_products,
        "current_node": "analyze_places"
    }


def analyze_fandom(state: AnalystState) -> AnalystState:
    """Analyze fandom and posts to identify which products fit best for buying"""
    print("  [Node] Analyzing fandom and posts for products...")
    
    posts_summary = state.get("posts_summary", {})
    fandom_data = state.get("fandom_data", {})
    script_summary = state.get("script_summary", {})
    vectorstore = state.get("vectorstore")
    messages = list(state.get("messages", []))
    
    if not fandom_data and not posts_summary:
        print("  [Warning] No fandom or posts data found")
        return {
            **state,
            "fandom_products": [],
            "current_node": "analyze_fandom"
        }
    
    # Get relevant context
    context_query = "fandom interests demographics identity public opinion sentiment posts"
    context = get_relevant_context(vectorstore, context_query, k=15)
    
    # Prepare data
    posts_info = json.dumps(posts_summary, indent=2) if posts_summary else "No posts summary"
    fandom_info = json.dumps(fandom_data, indent=2) if fandom_data else "No fandom data"
    script_info = json.dumps(script_summary, indent=2) if script_summary else "No script summary"
    
    # Use structured output LLM
    structured_llm = llm.with_structured_output(FandomProducts)
    
    prompt = f"""You are analyzing fandom interests and public opinion (from posts) to identify which products would fit best for buying by the fandom.

FANDOM DATA:
{fandom_info[:3000]}

POSTS SUMMARY (Public Opinion):
{posts_info[:3000]}

SCRIPT SUMMARY:
{script_info[:2000]}

RELEVANT CONTEXT:
{context[:2000] if context else "No additional context"}

Based on this analysis, identify products that would fit best for the fandom to buy. Consider:
1. **Fandom interests**: What does the fandom care about? What are their demographics, identity, and interests?
2. **Public opinion**: What do posts reveal about what fans want, like, or discuss?
3. **Sentiment**: What is the overall sentiment and feeling from the fandom?
4. **Product fit**: Which products would best match the fandom's interests and public opinion?

Suggest products that:
- Align with fandom interests and identity
- Match what public opinion suggests fans want
- Reflect the sentiment and feeling of the fandom
- Would be most appealing to this specific fandom

Each product must include:
- name: Product name
- description: Detailed description (2-3 sentences)
- why_it_was_choosen: Explanation referencing specific fandom interests, public opinion, sentiment, or demographics (2-3 sentences)
- url: URL to the product (use web search results when available)

Generate 5-15 diverse products based on fandom and post analysis."""
    
    try:
        result = structured_llm.invoke(prompt)
        products = result.products if hasattr(result, 'products') else []
        
        # Convert Pydantic models to dicts for state storage
        fandom_products = [product.model_dump() for product in products]
        
        # Enhance with web search if available
        if tavily_search and fandom_products:
            print("  [Step] Enhancing fandom products with web search...")
            for product in fandom_products[:5]:  # Search for top 5 products
                product_name = product.get("name", "")
                if product_name:
                    try:
                        search_query = f"{product_name} merchandise fan product"
                        search_response = tavily_search.invoke(search_query)
                        search_results = search_response.get("results", []) if isinstance(search_response, dict) else []
                        if search_results and search_results[0].get("url"):
                            product["url"] = search_results[0].get("url")
                            print(f"    ✓ Found URL for {product_name}")
                    except Exception as e:
                        print(f"    [Warning] Search failed for {product_name}: {e}")
        
        response_msg = HumanMessage(content=f"Analyzed fandom and posts, generated {len(fandom_products)} products")
        messages.append(response_msg)
        
        print(f"  [OK] Generated {len(fandom_products)} fandom-based products")
        
    except Exception as e:
        print(f"  [Error] Failed to analyze fandom: {e}")
        import traceback
        traceback.print_exc()
        fandom_products = []
    
    return {
        **state,
        "messages": messages,
        "fandom_products": fandom_products,
        "current_node": "analyze_fandom"
    }


def generate_product_categories(state: AnalystState) -> AnalystState:
    """Generate product categories based on analysis"""
    print("  [Node] Generating product categories...")
    
    script_characters = state.get("script_characters", [])
    script_places = state.get("script_places", [])
    script_summary = state.get("script_summary", {})
    posts_summary = state.get("posts_summary", {})
    fandom_data = state.get("fandom_data", {})
    vectorstore = state.get("vectorstore")
    messages = list(state.get("messages", []))
    
    # Get relevant context
    context_query = "characters places sentiment feeling looking personality interests fandom products merchandise categories"
    context = get_relevant_context(vectorstore, context_query, k=20)
    
    # Prepare comprehensive prompt
    characters_info = json.dumps(script_characters[:15], indent=2) if script_characters else "No characters data"
    places_info = json.dumps(script_places[:15], indent=2) if script_places else "No places data"
    script_info = json.dumps(script_summary, indent=2) if script_summary else "No script summary"
    posts_info = json.dumps(posts_summary, indent=2) if posts_summary else "No posts summary"
    fandom_info = json.dumps(fandom_data, indent=2) if fandom_data else "No fandom data"
    
    # Use structured output LLM
    structured_llm = llm.with_structured_output(ProductCategoryList)
    
    prompt = f"""You are a TV/cinema show analyst creating a product category list for a fandom. Based on all the provided information, generate product categories that would appeal to this fandom.

CHARACTERS DATA:
{characters_info[:3000]}

PLACES DATA:
{places_info[:2000]}

SCRIPT SUMMARY:
{script_info[:1500]}

POSTS SUMMARY (Public Opinion):
{posts_info[:1500]}

FANDOM DATA:
{fandom_info[:2000]}

RELEVANT CONTEXT:
{context[:2000] if context else "No additional context"}

Based on this comprehensive analysis, create a list of product categories (e.g., 'cup', 'tshirt', 'pants', 'poster', 'collectible', 'accessory', 'home decor', etc.). Consider:

1. **Character-based categories**: Based on character personalities, physical descriptions, "looking" (clothing/style), sentiments
2. **Place-based categories**: Based on places, atmosphere, mood, and plot descriptions
3. **Sentiment and feeling**: Consider the overall sentiment from script and posts, emotional context
4. **Fandom interests**: Consider what the fandom is interested in, their demographics, identity
5. **Context and themes**: Consider the plot summary, core ideas, and themes

Generate diverse product categories. Each category should have:
- category: The category name (e.g., 'tshirt', 'mug', 'poster')
- description: Why this category is relevant (2-3 sentences)
- context: Specific context from the analysis that supports this category (2-3 sentences)

Be creative but relevant. Consider all types of merchandise: apparel, accessories, collectibles, home decor, books, games, art, etc."""
    
    try:
        result = structured_llm.invoke(prompt)
        categories = result.categories if hasattr(result, 'categories') else []
        
        # Convert Pydantic models to dicts for state storage
        product_categories = [category.model_dump() for category in categories]
        
        response_msg = HumanMessage(content=f"Generated {len(product_categories)} product categories")
        messages.append(response_msg)
        
        print(f"  [OK] Generated {len(product_categories)} product categories")
        
    except Exception as e:
        print(f"  [Error] Failed to generate product categories: {e}")
        import traceback
        traceback.print_exc()
        product_categories = []
    
    return {
        **state,
        "messages": messages,
        "product_categories": product_categories,
        "current_node": "generate_categories"
    }


def search_products_for_categories(state: AnalystState) -> AnalystState:
    """Search internet for products in each category"""
    print("  [Node] Searching internet for products in each category...")
    
    product_categories = state.get("product_categories", [])
    script_characters = state.get("script_characters", [])
    script_places = state.get("script_places", [])
    script_summary = state.get("script_summary", {})
    posts_summary = state.get("posts_summary", {})
    fandom_data = state.get("fandom_data", {})
    messages = list(state.get("messages", []))
    
    # Get context for search queries
    show_name = script_summary.get("title", script_summary.get("name", ""))
    if not show_name:
        show_name = fandom_data.get("main_topic", {}).get("name", "")
    
    # Extract key character names
    character_names = [char.get("name", "") for char in script_characters[:5] if char.get("name")]
    character_context = ", ".join(character_names) if character_names else ""
    
    # Extract key themes
    themes = script_summary.get("themes", [])
    if isinstance(themes, str):
        themes = [themes]
    theme_context = ", ".join(themes[:3]) if themes else ""
    
    search_results_by_category = {}
    
    for category_data in product_categories:
        category = category_data.get("category", "")
        category_context = category_data.get("context", "")
        
        if not category:
            continue
        
        print(f"  [Step] Searching for products in category: {category}")
        
        # Build search query
        search_parts = [category]
        if show_name:
            search_parts.append(show_name)
        if character_context:
            search_parts.append(character_context.split(",")[0])  # Use first character
        if theme_context:
            search_parts.append(theme_context.split(",")[0])  # Use first theme
        
        search_query = " ".join(search_parts)
        
        if tavily_search is None:
            print(f"    [Info] Skipping search for {category} (Tavily API key not available)")
            search_results_by_category[category] = []
            continue
        
        try:
            search_response = tavily_search.invoke(search_query)
            
            # TavilySearch returns a dict with 'results' key
            search_results = search_response.get("results", []) if isinstance(search_response, dict) else []
            
            # Format search results
            formatted_results = []
            for result in search_results[:3]:  # Limit to top 3 results per category
                title = result.get("title", "")
                content = result.get("content", "")
                url = result.get("url", "")
                formatted_results.append({
                    "title": title,
                    "content": content[:300],  # Limit content length
                    "url": url
                })
            
            search_results_by_category[category] = formatted_results
            print(f"    ✓ Found {len(formatted_results)} results for {category}")
            
        except Exception as e:
            print(f"    [Warning] Search failed for {category}: {e}")
            search_results_by_category[category] = []
    
    # Store search results in state (we'll use them in next step)
    response_msg = HumanMessage(content=f"Searched internet for {len(product_categories)} product categories")
    messages.append(response_msg)
    
    print(f"  [OK] Internet search complete for {len(product_categories)} categories")
    
    return {
        **state,
        "messages": messages,
        "search_results_by_category": search_results_by_category,
        "current_node": "search_products"
    }


def combine_product_catalog(state: AnalystState) -> AnalystState:
    """Combine all product analyses into final catalog structure"""
    print("  [Node] Combining product analyses into final catalog...")
    
    character_products = state.get("character_products", [])
    place_products = state.get("place_products", [])
    fandom_products = state.get("fandom_products", [])
    messages = list(state.get("messages", []))
    
    # Combine into required structure with new field names
    product_catalog = {
        "characters": character_products,
        "places": place_products,
        "fandom": fandom_products
    }
    
    total_products = len(character_products) + len(place_products) + len(fandom_products)
    
    response_msg = HumanMessage(content=f"Combined {total_products} products into final catalog structure")
    messages.append(response_msg)
    
    print(f"  [OK] Combined catalog: {len(character_products)} character products, {len(place_products)} place products, {len(fandom_products)} fandom products")
    
    return {
        **state,
        "messages": messages,
        "product_catalog": product_catalog,
        "current_node": "combine_catalog"
    }


def write_product_catalog(state: AnalystState) -> AnalystState:
    """Write product catalog to JSON file"""
    print("  [Node] Writing product catalog to file...")
    
    product_catalog = state.get("product_catalog", {})
    output_dir = state.get("output_dir")
    
    if output_dir is None:
        print("  [Warning] No output_dir in state, skipping file write")
        return state
    
    # Output path: assets/analyst/output/product_analisis.json
    output_path = Path(output_dir) / "output" / "product_analisis.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Convert Python data structure to JSON only here
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(product_catalog, f, indent=2, ensure_ascii=False)
    
    total_products = len(product_catalog.get("products used by characters", [])) + len(product_catalog.get("products or items described on the places", [])) + len(product_catalog.get("products that might be interesting by the fandom and post opinions", []))
    print(f"  ✓ Written {total_products} products to {output_path}")
    print(f"    - Products used by characters: {len(product_catalog.get('products used by characters', []))}")
    print(f"    - Products or items described on the places: {len(product_catalog.get('products or items described on the places', []))}")
    print(f"    - Products that might be interesting by the fandom and post opinions: {len(product_catalog.get('products that might be interesting by the fandom and post opinions', []))}")
    
    return {
        **state,
        "current_node": "write_products"
    }


# Subgraphs
def create_character_analysis_subgraph():
    """Create a subgraph for character analysis"""
    character_graph = StateGraph(AnalystState)
    character_graph.add_node("analyze_characters", analyze_characters)
    character_graph.set_entry_point("analyze_characters")
    character_graph.add_edge("analyze_characters", END)
    return character_graph.compile()


def create_place_analysis_subgraph():
    """Create a subgraph for place analysis"""
    place_graph = StateGraph(AnalystState)
    place_graph.add_node("analyze_places", analyze_places)
    place_graph.set_entry_point("analyze_places")
    place_graph.add_edge("analyze_places", END)
    return place_graph.compile()


def create_fandom_analysis_subgraph():
    """Create a subgraph for fandom analysis"""
    fandom_graph = StateGraph(AnalystState)
    fandom_graph.add_node("analyze_fandom", analyze_fandom)
    fandom_graph.set_entry_point("analyze_fandom")
    fandom_graph.add_edge("analyze_fandom", END)
    return fandom_graph.compile()


def create_workflow():
    """Create the LangGraph workflow with subgraphs"""
    workflow = StateGraph(AnalystState)
    
    # Create subgraphs
    character_subgraph = create_character_analysis_subgraph()
    place_subgraph = create_place_analysis_subgraph()
    fandom_subgraph = create_fandom_analysis_subgraph()
    
    # Add nodes
    workflow.add_node("load_files", load_all_files_dynamically)
    workflow.add_node("analyze_characters", character_subgraph)
    workflow.add_node("analyze_places", place_subgraph)
    workflow.add_node("analyze_fandom", fandom_subgraph)
    workflow.add_node("combine_catalog", combine_product_catalog)
    workflow.add_node("write_products", write_product_catalog)
    
    # Set entry point
    workflow.set_entry_point("load_files")
    
    # Define flow: 
    # load_files -> analyze_characters -> analyze_places -> analyze_fandom -> combine_catalog -> write_products -> END
    workflow.add_edge("load_files", "analyze_characters")
    workflow.add_edge("analyze_characters", "analyze_places")
    workflow.add_edge("analyze_places", "analyze_fandom")
    workflow.add_edge("analyze_fandom", "combine_catalog")
    workflow.add_edge("combine_catalog", "write_products")
    workflow.add_edge("write_products", END)
    
    return workflow.compile()


def process_analyst_files(input_dir: Path, asset_name: str, output_dir: Path):
    """Process all input files and generate product catalog"""
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Processing asset: {asset_name if asset_name else 'root'}")
    print(f"Input directory: {input_dir / asset_name if asset_name else input_dir}")
    print(f"Output directory: {output_dir}\n")
    
    # Create workflow
    workflow = create_workflow()
    
    # Initialize state
    initial_state: AnalystState = {
        "input_dir": str(input_dir),
        "asset_name": asset_name,
        "loaded_files": {},
        "file_identifications": {},
        "script_characters": [],
        "script_places": [],
        "script_summary": {},
        "posts_summary": {},
        "fandom_data": {},
        "messages": [],
        "vectorstore": None,
        "product_categories": [],
        "search_results_by_category": {},
        "character_products": [],
        "place_products": [],
        "fandom_products": [],
        "product_catalog": {},
        "current_node": "",
        "output_dir": str(output_dir)
    }
    
    # Run workflow
    try:
        print("  [Workflow] Starting analyst workflow...")
        result = workflow.invoke(initial_state)
        
        product_catalog = result.get('product_catalog', {})
        
        if product_catalog:
            total_products = len(product_catalog.get("products used by characters", [])) + len(product_catalog.get("products or items described on the places", [])) + len(product_catalog.get("products that might be interesting by the fandom and post opinions", []))
            print(f"\n  ✓ Analysis complete:")
            print(f"    - Total products generated: {total_products}")
            print(f"    - Products used by characters: {len(product_catalog.get('products used by characters', []))}")
            print(f"    - Products or items described on the places: {len(product_catalog.get('products or items described on the places', []))}")
            print(f"    - Products that might be interesting by the fandom and post opinions: {len(product_catalog.get('products that might be interesting by the fandom and post opinions', []))}")
            print(f"    - Output file: {output_dir / 'output' / 'product_analisis.json'}")
        else:
            print("\n  [Warning] No products generated")
        
    except Exception as e:
        print(f"\n  [X] Error processing files: {e}")
        import traceback
        traceback.print_exc()
        return
    
    print("\nAnalyst processing complete!")


def main():
    """Main entry point"""
    # Print configuration
    print_config_info()
    
    # Get paths
    project_root = Path(__file__).parent.parent
    input_dir = project_root / "assets" / "analyst"
    output_dir = project_root / "assets" / "analyst"
    
    # The PRD says input assets are under assets/analyst/{asset_name}/{file}
    # We'll use empty asset_name to read from the direct structure
    # If you need to support subdirectories, pass the asset_name parameter
    asset_name = ""
    
    print("=" * 60)
    print("Analyst Agent - LangGraph Workflow")
    print("=" * 60)
    print(f"Input directory: {input_dir}")
    print(f"Output directory: {output_dir}\n")
    
    # Process analyst files
    process_analyst_files(input_dir, asset_name, output_dir)


if __name__ == "__main__":
    main()
