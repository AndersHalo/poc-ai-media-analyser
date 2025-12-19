"""
Analyst Agent - LangGraph Workflow
Analyzes TV/cinema show data (characters, places, plot, posts, fandom) to create a product catalog
based on fandom interests and character/place analysis.
"""

import json
from pathlib import Path
from typing import TypedDict, Annotated, Sequence, List, Dict, Any, Optional
from operator import add
from datetime import datetime

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_tavily import TavilySearch
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from dotenv import load_dotenv
from pydantic import BaseModel, Field

# Load environment variables
load_dotenv()

# Initialize LLM
llm = ChatOllama(model="qwen3:14b", temperature=0.5)

# Initialize embeddings for context
embeddings = OllamaEmbeddings(model="qwen3-embedding:8b")

# Initialize Tavily search tool for internet product search (if API key is available)
tavily_search = None
try:
    import os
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
    product_catalog: List[Dict[str, Any]]  # Product catalog (Python data structure)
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


def analyze_content(state: AnalystState) -> AnalystState:
    """Analyze all loaded content for product ideas"""
    print("  [Node] Analyzing content (characters, places, sentiment, fandom)...")
    
    script_characters = state.get("script_characters", [])
    script_places = state.get("script_places", [])
    script_summary = state.get("script_summary", {})
    posts_summary = state.get("posts_summary", {})
    fandom_data = state.get("fandom_data", {})
    vectorstore = state.get("vectorstore")
    messages = list(state.get("messages", []))
    
    # Get comprehensive context
    context_query = "characters personality looking physical description sentiments places atmosphere mood sentiment feeling emotion context opinion public fandom interests"
    context = get_relevant_context(vectorstore, context_query, k=20)
    
    response_msg = HumanMessage(content=f"Analyzed {len(script_characters)} characters, {len(script_places)} places, script summary, posts summary, and fandom data")
    messages.append(response_msg)
    
    print(f"  [OK] Content analysis complete")
    
    return {
        **state,
        "messages": messages,
        "current_node": "analyze_content"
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


def generate_product_catalog(state: AnalystState) -> AnalystState:
    """Generate final product catalog based on categories and search results"""
    print("  [Node] Generating final product catalog...")
    
    product_categories = state.get("product_categories", [])
    search_results_by_category = state.get("search_results_by_category", {})
    script_characters = state.get("script_characters", [])
    script_places = state.get("script_places", [])
    script_summary = state.get("script_summary", {})
    posts_summary = state.get("posts_summary", {})
    fandom_data = state.get("fandom_data", {})
    vectorstore = state.get("vectorstore")
    messages = list(state.get("messages", []))
    
    # Get comprehensive context
    context_query = "characters places sentiment feeling looking personality interests fandom products merchandise"
    context = get_relevant_context(vectorstore, context_query, k=20)
    
    # Prepare data
    characters_info = json.dumps(script_characters[:15], indent=2) if script_characters else "No characters data"
    places_info = json.dumps(script_places[:15], indent=2) if script_places else "No places data"
    script_info = json.dumps(script_summary, indent=2) if script_summary else "No script summary"
    posts_info = json.dumps(posts_summary, indent=2) if posts_summary else "No posts summary"
    fandom_info = json.dumps(fandom_data, indent=2) if fandom_data else "No fandom data"
    categories_info = json.dumps(product_categories, indent=2) if product_categories else "No categories"
    search_info = json.dumps(search_results_by_category, indent=2) if search_results_by_category else "No search results"
    
    # Use structured output LLM
    structured_llm = llm.with_structured_output(ProductCatalog)
    
    prompt = f"""You are a TV/cinema show analyst creating a final product catalog for a fandom. Based on the analysis, product categories, and internet search results, generate specific products that would appeal to this fandom.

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

PRODUCT CATEGORIES:
{categories_info[:2000]}

INTERNET SEARCH RESULTS (by category):
{search_info[:3000]}

RELEVANT CONTEXT:
{context[:2000] if context else "No additional context"}

Based on this comprehensive analysis, create a product catalog. For each product:

1. **Use the internet search results**: Select relevant products from the search results and use their URLs. If a search result is relevant, use it.
2. **Create new products if needed**: If search results don't have good matches, create new product ideas based on the categories and context.
3. **Consider all factors**: Character traits, places, sentiment, fandom interests, public opinion, plot themes.

Each product must include:
- name: A creative, appealing product name
- description: Detailed description (2-3 sentences) of what the product is
- why_it_was_choosen: Detailed explanation (2-3 sentences) referencing specific:
  * Character traits, looking, sentiments, or personalities
  * Places, atmosphere, or mood
  * Sentiment, feeling, or public opinion
  * Fandom interests, demographics, or identity
  * Plot themes or core ideas
- url: URL to the product (use URLs from search results when available, or create realistic example URLs like "https://example.com/product-name" if creating new products)

Generate 10-20 diverse products across the categories. Prioritize products from search results when they match the context well."""
    
    try:
        result = structured_llm.invoke(prompt)
        products = result.products if hasattr(result, 'products') else []
        
        # Convert Pydantic models to dicts for state storage
        product_catalog = [product.model_dump() for product in products]
        
        response_msg = HumanMessage(content=f"Generated {len(product_catalog)} products")
        messages.append(response_msg)
        
        print(f"  [OK] Generated {len(product_catalog)} products")
        
    except Exception as e:
        print(f"  [Error] Failed to generate product catalog: {e}")
        import traceback
        traceback.print_exc()
        product_catalog = []
    
    return {
        **state,
        "messages": messages,
        "product_catalog": product_catalog,
        "current_node": "generate_products"
    }


def write_product_catalog(state: AnalystState) -> AnalystState:
    """Write product catalog to JSON file"""
    print("  [Node] Writing product catalog to file...")
    
    product_catalog = state.get("product_catalog", [])
    output_dir = state.get("output_dir")
    
    if output_dir is None:
        print("  [Warning] No output_dir in state, skipping file write")
        return state
    
    output_path = Path(output_dir) / "fandom_products.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Convert Python data structure to JSON only here
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(product_catalog, f, indent=2, ensure_ascii=False)
    
    print(f"  ✓ Written {len(product_catalog)} products to {output_path}")
    
    return {
        **state,
        "current_node": "write_products"
    }


# Subgraphs
def create_analysis_subgraph():
    """Create a subgraph for content analysis"""
    analysis_graph = StateGraph(AnalystState)
    analysis_graph.add_node("analyze_content", analyze_content)
    analysis_graph.set_entry_point("analyze_content")
    analysis_graph.add_edge("analyze_content", END)
    return analysis_graph.compile()


def create_category_generation_subgraph():
    """Create a subgraph for category generation"""
    category_graph = StateGraph(AnalystState)
    category_graph.add_node("generate_categories", generate_product_categories)
    category_graph.set_entry_point("generate_categories")
    category_graph.add_edge("generate_categories", END)
    return category_graph.compile()


def create_product_search_subgraph():
    """Create a subgraph for product search"""
    search_graph = StateGraph(AnalystState)
    search_graph.add_node("search_products", search_products_for_categories)
    search_graph.set_entry_point("search_products")
    search_graph.add_edge("search_products", END)
    return search_graph.compile()


def create_workflow():
    """Create the LangGraph workflow with subgraphs"""
    workflow = StateGraph(AnalystState)
    
    # Create subgraphs
    analysis_subgraph = create_analysis_subgraph()
    category_subgraph = create_category_generation_subgraph()
    search_subgraph = create_product_search_subgraph()
    
    # Add nodes
    workflow.add_node("load_files", load_all_files_dynamically)
    workflow.add_node("analysis", analysis_subgraph)
    workflow.add_node("categories", category_subgraph)
    workflow.add_node("search", search_subgraph)
    workflow.add_node("generate_products", generate_product_catalog)
    workflow.add_node("write_products", write_product_catalog)
    
    # Set entry point
    workflow.set_entry_point("load_files")
    
    # Define flow: load_files -> analysis -> categories -> search -> generate_products -> write_products -> END
    workflow.add_edge("load_files", "analysis")
    workflow.add_edge("analysis", "categories")
    workflow.add_edge("categories", "search")
    workflow.add_edge("search", "generate_products")
    workflow.add_edge("generate_products", "write_products")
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
        "product_catalog": [],
        "current_node": "",
        "output_dir": str(output_dir)
    }
    
    # Run workflow
    try:
        print("  [Workflow] Starting analyst workflow...")
        result = workflow.invoke(initial_state)
        
        product_catalog = result.get('product_catalog', [])
        
        if product_catalog:
            print(f"\n  ✓ Analysis complete:")
            print(f"    - Products generated: {len(product_catalog)}")
            print(f"    - Output file: {output_dir / 'fandom_products.json'}")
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
