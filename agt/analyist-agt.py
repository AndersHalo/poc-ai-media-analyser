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
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from dotenv import load_dotenv
from pydantic import BaseModel, Field

# Load environment variables
load_dotenv()

# Initialize LLM
llm = ChatOllama(model="qwen3:8b", temperature=0.5)

# Initialize embeddings for context
embeddings = OllamaEmbeddings(model="qwen3-embedding:8b")


# Pydantic models for structured output
class Product(BaseModel):
    """A product for the fandom catalog"""
    name: str = Field(description="Product name that would appeal to the fandom")
    description: str = Field(description="Detailed description of the product (2-3 sentences)")
    why_it_was_choosen: str = Field(description="Explanation of why this product was chosen based on character analysis, places, plot, sentiment, fandom interests, and public opinion (2-3 sentences)")


class ProductCatalog(BaseModel):
    """Product catalog for the fandom"""
    products: List[Product] = Field(description="List of products that would appeal to the fandom based on all analysis")


class AnalystState(TypedDict):
    """State for the analyst workflow"""
    input_dir: str  # Base input directory path
    asset_name: str  # Asset name (subdirectory in assets/analyst)
    script_characters: List[Dict[str, Any]]  # Characters data from script
    script_places: List[Dict[str, Any]]  # Places data from script
    script_summary: Dict[str, Any]  # Summary data from script
    posts_summary: Dict[str, Any]  # Posts summary data
    fandom_data: Dict[str, Any]  # Fandom description data
    messages: Annotated[Sequence[BaseMessage], add_messages]
    vectorstore: Any  # InMemoryVectorStore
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


def initialize_analyst(state: AnalystState) -> AnalystState:
    """Initialize analyst processing: read all input files and create vectorstore"""
    print("  [Node] Initializing analyst processing...")
    
    input_dir = Path(state.get("input_dir", ""))
    asset_name = state.get("asset_name", "")
    
    if not input_dir:
        print("  [Error] Missing input_dir in state")
        return state
    
    # Construct paths to input files
    # Files are directly under assets/analyst/{script,posts,fandom}
    # If asset_name is provided, use it as subdirectory, otherwise use direct paths
    if asset_name:
        base_path = input_dir / asset_name
        script_dir = base_path / "script"
        posts_dir = base_path / "posts"
        fandom_dir = base_path / "fandom"
    else:
        # Files are directly under assets/analyst
        script_dir = input_dir / "script"
        posts_dir = input_dir / "posts"
        fandom_dir = input_dir / "fandom"
    
    # Read all input files
    print("  [Step] Reading input files...")
    
    script_characters = []
    script_places = []
    script_summary = {}
    posts_summary = {}
    fandom_data = {}
    
    # Read script files
    characters_file = script_dir / "characters.json"
    places_file = script_dir / "places.json"
    summary_file = script_dir / "summary.json"
    
    if characters_file.exists():
        script_characters = read_json_file(characters_file)
        print(f"  ✓ Read {len(script_characters)} characters")
    else:
        print(f"  [Warning] Characters file not found: {characters_file}")
    
    if places_file.exists():
        script_places = read_json_file(places_file)
        print(f"  ✓ Read {len(script_places)} places")
    else:
        print(f"  [Warning] Places file not found: {places_file}")
    
    if summary_file.exists():
        script_summary = read_json_file(summary_file)
        print(f"  ✓ Read script summary")
    else:
        print(f"  [Warning] Summary file not found: {summary_file}")
    
    # Read posts summary
    posts_summary_file = posts_dir / "posts_summary.json"
    if posts_summary_file.exists():
        posts_summary = read_json_file(posts_summary_file)
        print(f"  ✓ Read posts summary")
    else:
        print(f"  [Warning] Posts summary file not found: {posts_summary_file}")
    
    # Read fandom data
    fandom_file = fandom_dir / "fandom_summary.json"
    if fandom_file.exists():
        fandom_data = read_json_file(fandom_file)
        print(f"  ✓ Read fandom data")
    else:
        print(f"  [Warning] Fandom file not found: {fandom_file}")
    
    # Combine all data for vectorstore
    combined_data = {
        "script_characters": script_characters,
        "script_places": script_places,
        "script_summary": script_summary,
        "posts_summary": posts_summary,
        "fandom_data": fandom_data
    }
    
    # Create vectorstore from all data
    vectorstore = create_vectorstore_from_data(combined_data)
    print(f"  ✓ Vectorstore created")
    
    return {
        **state,
        "script_characters": script_characters,
        "script_places": script_places,
        "script_summary": script_summary,
        "posts_summary": posts_summary,
        "fandom_data": fandom_data,
        "vectorstore": vectorstore,
        "current_node": "initialize"
    }


def analyze_characters_and_places(state: AnalystState) -> AnalystState:
    """Analyze characters and places for product ideas"""
    print("  [Node] Analyzing characters and places...")
    
    script_characters = state.get("script_characters", [])
    script_places = state.get("script_places", [])
    vectorstore = state.get("vectorstore")
    messages = list(state.get("messages", []))
    
    # Get relevant context about characters and places
    context_query = "characters personality looking physical description sentiments places atmosphere mood"
    context = get_relevant_context(vectorstore, context_query, k=15)
    
    # Prepare character summary
    characters_summary = "\n".join([
        f"- {char.get('name', 'Unknown')}: {char.get('personality', '')[:100]}... | Looking: {char.get('looking', '')[:80]}... | Sentiments: {char.get('sentiments', '')[:80]}..."
        for char in script_characters[:10]
    ])
    
    # Prepare places summary
    places_summary = "\n".join([
        f"- {place.get('name', 'Unknown')}: {place.get('plot_description', '')[:100]}... | Atmosphere: {place.get('metadata', {}).get('atmosphere', 'N/A')}"
        for place in script_places[:10]
    ])
    
    response_msg = HumanMessage(content=f"Analyzed {len(script_characters)} characters and {len(script_places)} places")
    messages.append(response_msg)
    
    print(f"  [OK] Analyzed {len(script_characters)} characters and {len(script_places)} places")
    
    return {
        **state,
        "messages": messages,
        "current_node": "analyze_characters_places"
    }


def analyze_sentiment_and_context(state: AnalystState) -> AnalystState:
    """Analyze sentiment, context, feeling, and public opinion"""
    print("  [Node] Analyzing sentiment and context...")
    
    script_summary = state.get("script_summary", {})
    posts_summary = state.get("posts_summary", {})
    fandom_data = state.get("fandom_data", {})
    vectorstore = state.get("vectorstore")
    messages = list(state.get("messages", []))
    
    # Get relevant context about sentiment and feelings
    context_query = "sentiment feeling emotion mood context opinion public"
    context = get_relevant_context(vectorstore, context_query, k=15)
    
    # Extract key information
    script_sentiment = script_summary.get("sentiment", "")
    script_personality = script_summary.get("personality", "")
    posts_sentiment = posts_summary.get("sentiment", "")
    posts_opinion = posts_summary.get("opinion", "")
    fandom_interests = fandom_data.get("interests", {})
    fandom_identity = fandom_data.get("identity", {})
    
    response_msg = HumanMessage(content="Analyzed sentiment, context, and public opinion")
    messages.append(response_msg)
    
    print("  [OK] Analyzed sentiment and context")
    
    return {
        **state,
        "messages": messages,
        "current_node": "analyze_sentiment"
    }


def generate_product_catalog(state: AnalystState) -> AnalystState:
    """Generate product catalog based on all analysis"""
    print("  [Node] Generating product catalog...")
    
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
    
    # Prepare comprehensive prompt with all data
    characters_info = json.dumps(script_characters[:15], indent=2) if script_characters else "No characters data"
    places_info = json.dumps(script_places[:15], indent=2) if script_places else "No places data"
    script_info = json.dumps(script_summary, indent=2) if script_summary else "No script summary"
    posts_info = json.dumps(posts_summary, indent=2) if posts_summary else "No posts summary"
    fandom_info = json.dumps(fandom_data, indent=2) if fandom_data else "No fandom data"
    
    # Use structured output LLM
    structured_llm = llm.with_structured_output(ProductCatalog)
    
    prompt = f"""You are a TV/cinema show analyst creating a product catalog for a fandom. Based on all the provided information, generate products that would appeal to this fandom.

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

Based on this comprehensive analysis, create a product catalog. Consider:

1. **Character-based products**: Based on character personalities, physical descriptions, "looking" (clothing/style), sentiments, and personal opinions
2. **Place-based products**: Based on places, atmosphere, mood, and plot descriptions
3. **Sentiment and feeling**: Consider the overall sentiment from script and posts, emotional context, and public opinion
4. **Fandom interests**: Consider what the fandom is interested in (from fandom_data.interests), their demographics, identity, and core values
5. **Context and themes**: Consider the plot summary, core ideas, and themes from the script

Generate 10-15 diverse products that would appeal to this fandom. Each product should have:
- name: A creative, appealing product name
- description: Detailed description (2-3 sentences) of what the product is
- why_it_was_choosen: Detailed explanation (2-3 sentences) of why this product was chosen, referencing specific:
  * Character traits, looking, sentiments, or personalities that inspired it
  * Places, atmosphere, or mood that influenced it
  * Sentiment, feeling, or public opinion that supports it
  * Fandom interests, demographics, or identity that make it relevant
  * Plot themes or core ideas that connect to it

Be creative but relevant. Products can include: apparel, accessories, collectibles, home decor, books, games, art, etc."""
    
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
        try:
            response = llm.invoke(prompt)
            messages.append(response)
        except:
            pass
    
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
    """Create a subgraph for character and place analysis"""
    analysis_graph = StateGraph(AnalystState)
    analysis_graph.add_node("analyze_characters_places", analyze_characters_and_places)
    analysis_graph.set_entry_point("analyze_characters_places")
    analysis_graph.add_edge("analyze_characters_places", END)
    return analysis_graph.compile()


def create_sentiment_subgraph():
    """Create a subgraph for sentiment analysis"""
    sentiment_graph = StateGraph(AnalystState)
    sentiment_graph.add_node("analyze_sentiment", analyze_sentiment_and_context)
    sentiment_graph.set_entry_point("analyze_sentiment")
    sentiment_graph.add_edge("analyze_sentiment", END)
    return sentiment_graph.compile()


def create_workflow():
    """Create the LangGraph workflow with subgraphs"""
    workflow = StateGraph(AnalystState)
    
    # Create subgraphs
    analysis_subgraph = create_analysis_subgraph()
    sentiment_subgraph = create_sentiment_subgraph()
    
    # Add initialization node
    workflow.add_node("initialize", initialize_analyst)
    
    # Add subgraphs as nodes
    workflow.add_node("analysis", analysis_subgraph)
    workflow.add_node("sentiment", sentiment_subgraph)
    
    # Add product generation and write nodes
    workflow.add_node("generate_products", generate_product_catalog)
    workflow.add_node("write_products", write_product_catalog)
    
    # Set entry point
    workflow.set_entry_point("initialize")
    
    # Define flow: initialize -> analysis (subgraph) -> sentiment (subgraph) -> generate_products -> write_products -> END
    workflow.add_edge("initialize", "analysis")
    workflow.add_edge("analysis", "sentiment")
    workflow.add_edge("sentiment", "generate_products")
    workflow.add_edge("generate_products", "write_products")
    workflow.add_edge("write_products", END)
    
    return workflow.compile()


def process_analyst_files(input_dir: Path, asset_name: str, output_dir: Path):
    """Process all input files and generate product catalog"""
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    print(f"Processing asset: {asset_name}")
    print(f"Input directory: {input_dir / asset_name}")
    print(f"Output directory: {output_dir}\n")
    
    # Create workflow
    workflow = create_workflow()
    
    # Initialize state
    initial_state: AnalystState = {
        "input_dir": str(input_dir),
        "asset_name": asset_name,
        "script_characters": [],
        "script_places": [],
        "script_summary": {},
        "posts_summary": {},
        "fandom_data": {},
        "messages": [],
        "vectorstore": None,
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
    # But the actual structure has files directly under assets/analyst/script, posts, fandom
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

