"""
Script Analysis Workflow using LangGraph.
Extracts characters and locations (scenes) from PDF scripts with web enrichment.
"""
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_core.vectorstores import InMemoryVectorStore
from langchain.tools import tool
from langchain.messages import HumanMessage, SystemMessage, AnyMessage
from langgraph.graph import StateGraph, START, END
from typing_extensions import TypedDict, Annotated, Literal
from typing import List, Optional, Dict, Any
import operator
import bs4
import httpx
import re
import sys
from urllib.parse import quote


# ============================================================================
# STATE DEFINITION
# ============================================================================

class ScriptAnalysisState(TypedDict):
    """State for script analysis workflow."""
    # Input
    file_path: str
    user_query: str
    
    # Document processing
    vector_store: Optional[InMemoryVectorStore]
    embeddings: Optional[OllamaEmbeddings]
    all_documents: List[Any]
    document_initialized: bool
    
    # Extracted data
    characters_raw: str  # Raw character information from script
    locations_raw: str   # Raw location information from script
    characters_list: List[Dict[str, Any]]  # Processed characters
    locations_list: List[Dict[str, Any]]   # Processed locations
    
    # Script analysis
    script_summary: str  # Summary of the entire script
    script_plot: str    # Plot of the script
    script_sentiment: str  # Agent's personal opinion and sentiment
    
    # Messages for LLM interaction
    messages: Annotated[List[AnyMessage], operator.add]
    
    # Final output
    final_output: str
    
    # Workflow control
    current_step: str


# ============================================================================
# TOOLS
# ============================================================================

@tool
def search_web_for_character(character_name: str) -> str:
    """Search web for character information. Returns empty string if no information available.
    All web information must be marked with '*web search*'."""
    print(f"[TOOL] Searching web for character: {character_name}")
    
    try:
        search_query = f"{character_name} character personality"
        search_url = f"https://html.duckduckgo.com/html/?q={quote(search_query)}"
        
        with httpx.Client(timeout=10.0) as client:
            response = client.get(search_url, headers={
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
            })
            
            if response.status_code == 200:
                soup = bs4.BeautifulSoup(response.text, 'html.parser')
                results = soup.find_all(['p', 'div'], class_=lambda x: x and (
                    'result' in x.lower() or 'snippet' in x.lower()
                ))
                
                if results:
                    content = f"*web search* Information about '{character_name}':\n\n"
                    for result in results[:3]:
                        text = result.get_text(strip=True) if result else ""
                        if text and len(text) > 20:
                            content += f"*web search* {text[:500]}...\n\n"
                    
                    if len(content) > len(f"*web search* Information about '{character_name}':\n\n"):
                        print(f"[TOOL] Web information found for {character_name}")
                        return content
        
        print(f"[TOOL] No web information available for {character_name} (showing empty)")
        return ""
    
    except Exception as e:
        print(f"[TOOL] Web search failed for {character_name}: {str(e)} (showing empty)")
        return ""


@tool
def search_web_for_location(location_name: str) -> str:
    """Search web for location/scene information. Returns empty string if no information available.
    All web information must be marked with '*web search*'."""
    print(f"[TOOL] Searching web for location: {location_name}")
    
    try:
        search_query = f"{location_name} location place description"
        search_url = f"https://html.duckduckgo.com/html/?q={quote(search_query)}"
        
        with httpx.Client(timeout=10.0) as client:
            response = client.get(search_url, headers={
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
            })
            
            if response.status_code == 200:
                soup = bs4.BeautifulSoup(response.text, 'html.parser')
                results = soup.find_all(['p', 'div'], class_=lambda x: x and (
                    'result' in x.lower() or 'snippet' in x.lower()
                ))
                
                if results:
                    content = f"*web search* Information about location '{location_name}':\n\n"
                    for result in results[:3]:
                        text = result.get_text(strip=True) if result else ""
                        if text and len(text) > 20:
                            content += f"*web search* {text[:500]}...\n\n"
                    
                    if len(content) > len(f"*web search* Information about location '{location_name}':\n\n"):
                        print(f"[TOOL] Web information found for {location_name}")
                        return content
        
        print(f"[TOOL] No web information available for {location_name} (showing empty)")
        return ""
    
    except Exception as e:
        print(f"[TOOL] Web search failed for {location_name}: {str(e)} (showing empty)")
        return ""


def extract_character_content(vector_store: InMemoryVectorStore, all_documents: List) -> str:
    """Extract character-related content from script."""
    queries = [
        "characters names dialogue",
        "character introduction",
        "character speaking",
        "character description"
    ]
    all_content = []
    seen = set()
    
    for query in queries:
        results = vector_store.similarity_search(query, k=10)
        for doc in results:
            page = doc.metadata.get('page', 'Unknown')
            key = f"{page}_{doc.page_content[:100]}"
            if key not in seen:
                seen.add(key)
                all_content.append(f"--- Page {page} ---\n{doc.page_content}\n")
    
    # Search for character name patterns (uppercase names)
    pattern = re.compile(r'^([A-Z][A-Z\s]+?)(?:\s*:|\s*\(|$)', re.MULTILINE)
    for doc in all_documents:
        if pattern.search(doc.page_content):
            page = doc.metadata.get('page', 'Unknown')
            key = f"{page}_pattern_{doc.page_content[:100]}"
            if key not in seen:
                seen.add(key)
                all_content.append(f"--- Page {page} ---\n{doc.page_content}\n")
    
    return "\n".join(all_content) if all_content else "No character information found."


def extract_location_content(vector_store: InMemoryVectorStore, all_documents: List) -> str:
    """Extract location/scene-related content from script."""
    queries = [
        "scene location place setting",
        "INT EXT interior exterior",
        "location description"
    ]
    
    all_content = []
    seen = set()
    
    for query in queries:
        results = vector_store.similarity_search(query, k=5)
        for doc in results:
            page = doc.metadata.get('page', 'Unknown')
            key = f"{page}_{doc.page_content[:100]}"
            if key not in seen:
                seen.add(key)
                all_content.append(f"--- Page {page} ---\n{doc.page_content}\n")
    
    # Search for explicit scene markers
    scene_pattern = re.compile(r'(?:SCENE|Scene|INT\.|EXT\.|INT|EXT)\s+.*?', re.IGNORECASE)
    for doc in all_documents:
        if scene_pattern.search(doc.page_content):
            page = doc.metadata.get('page', 'Unknown')
            key = f"{page}_{doc.page_content[:100]}"
            if key not in seen:
                seen.add(key)
                all_content.append(f"--- Page {page} ---\n{doc.page_content}\n")
    
    return "\n".join(all_content) if all_content else "No location/scene information found."


def extract_full_script_content(all_documents: List) -> str:
    """Extract full script content for summary and plot analysis."""
    all_content = []
    seen = set()
    
    for doc in all_documents:
        page = doc.metadata.get('page', 'Unknown')
        key = f"{page}_{doc.page_content[:100]}"
        if key not in seen:
            seen.add(key)
            all_content.append(f"--- Page {page} ---\n{doc.page_content}\n")
    
    return "\n".join(all_content) if all_content else "No script content found."


# ============================================================================
# LLM SETUP
# ============================================================================

llm = ChatOllama(model="qwen3:8b", temperature=0)


# ============================================================================
# WORKFLOW NODES
# ============================================================================

def initialize_document(state: ScriptAnalysisState) -> dict:
    """Initialize document and create embeddings."""
    print(f"[WORKFLOW] Initializing document: {state['file_path']}")
    
    try:
        print(f"[TOOL] Loading PDF: {state['file_path']}")
        loader = PyPDFLoader(state['file_path'])
        raw_docs = loader.load()
        
        print(f"[TOOL] Splitting document into chunks...")
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200,
            add_start_index=True
        )
        all_documents = text_splitter.split_documents(raw_docs)
        
        print(f"[TOOL] Creating embeddings and vector store...")
        embeddings = OllamaEmbeddings(model="qwen3-embedding:8b")
        vector_store = InMemoryVectorStore(embeddings)
        vector_store.add_documents(documents=all_documents)
        
        print(f"[TOOL] Document initialized: {len(all_documents)} chunks from {len(raw_docs)} pages\n")
        
        return {
            "vector_store": vector_store,
            "embeddings": embeddings,
            "all_documents": all_documents,
            "document_initialized": True,
            "current_step": "document_initialized"
        }
    except Exception as e:
        print(f"[ERROR] Failed to initialize document: {str(e)}")
        raise


def extract_characters(state: ScriptAnalysisState) -> dict:
    """Extract character information from script."""
    print(f"[WORKFLOW] Extracting characters...")
    
    if not state.get("document_initialized"):
        return {"characters_raw": "Document not initialized."}
    
    vector_store = state["vector_store"]
    all_documents = state["all_documents"]
    
    characters_raw = extract_character_content(vector_store, all_documents)
    
    return {
        "characters_raw": characters_raw,
        "current_step": "characters_extracted"
    }


def extract_locations(state: ScriptAnalysisState) -> dict:
    """Extract location/scene information from script."""
    print(f"[WORKFLOW] Extracting locations...")
    
    if not state.get("document_initialized"):
        return {"locations_raw": "Document not initialized."}
    
    vector_store = state["vector_store"]
    all_documents = state["all_documents"]
    
    locations_raw = extract_location_content(vector_store, all_documents)
    
    return {
        "locations_raw": locations_raw,
        "current_step": "locations_extracted"
    }


def process_characters(state: ScriptAnalysisState) -> dict:
    """Process characters using LLM to extract structured information."""
    print(f"[WORKFLOW] Processing characters with LLM...")
    
    characters_raw = state.get("characters_raw", "")
    if not characters_raw or "No character information found" in characters_raw:
        return {
            "characters_list": [],
            "current_step": "characters_processed"
        }
    
    prompt = f"""You are a script analysis expert. Analyze the following character-related content from a script and extract ALL characters.

For each character, provide:
- Name
- Description based on script (personality, appearance, behavior)
- Sentiments: primary emotions, emotional state, emotional arc
- Role in script (protagonist, antagonist, supporting, minor, etc.)
- Key dialogue examples
- Page numbers where they appear

Character content from script:
{characters_raw[:5000]}

Provide a structured list of all characters found. Be thorough and include ALL characters, not just main ones."""

    response = llm.invoke([SystemMessage(content=prompt)])
    characters_text = response.content
    
    # Parse characters (simple approach - in production, use structured output)
    characters_list = []
    # The LLM will format characters, we'll process them in the enrichment step
    
    return {
        "characters_list": [{"raw_analysis": characters_text}],
        "current_step": "characters_processed"
    }


def process_locations(state: ScriptAnalysisState) -> dict:
    """Process locations using LLM to extract structured information."""
    print(f"[WORKFLOW] Processing locations with LLM...")
    
    locations_raw = state.get("locations_raw", "")
    if not locations_raw or "No location/scene information found" in locations_raw:
        return {
            "locations_list": [],
            "current_step": "locations_processed"
        }
    
    prompt = f"""You are a script analysis expert. Analyze the following location/scene-related content from a script and extract ALL locations/scenes.

For each location/scene, provide:
- Location/scene name
- Type (INT/EXT - Interior/Exterior)
- Full description based on script
- What happens in the scene
- Characters present
- Page numbers where it appears

Location content from script:
{locations_raw[:5000]}

Provide a structured list of all locations/scenes found. Be thorough and include ALL locations."""

    response = llm.invoke([SystemMessage(content=prompt)])
    locations_text = response.content
    
    return {
        "locations_list": [{"raw_analysis": locations_text}],
        "current_step": "locations_processed"
    }


def analyze_script_summary(state: ScriptAnalysisState) -> dict:
    """Analyze the entire script to provide summary, plot, and sentiment."""
    print(f"[WORKFLOW] Analyzing script summary, plot, and sentiment...")
    
    if not state.get("document_initialized"):
        return {
            "script_summary": "Document not initialized.",
            "script_plot": "Document not initialized.",
            "script_sentiment": "Document not initialized.",
            "current_step": "script_analyzed"
        }
    
    all_documents = state["all_documents"]
    
    # Extract full script content (limit to avoid token limits, but get representative sample)
    full_content = extract_full_script_content(all_documents)
    
    # Limit content to avoid token limits - take samples from beginning, middle, and end
    content_parts = full_content.split('\n')
    total_lines = len(content_parts)
    
    # Sample strategy: take first 30%, middle 30%, and last 30% of content
    sample_size = min(15000, len(full_content))  # Limit to ~15k chars
    if len(full_content) > sample_size:
        # Take beginning, middle, and end portions
        begin = full_content[:sample_size//3]
        middle_start = len(full_content) // 2 - sample_size//6
        middle = full_content[middle_start:middle_start + sample_size//3]
        end = full_content[-sample_size//3:]
        sampled_content = f"{begin}\n\n[... MIDDLE PORTION ...]\n\n{middle}\n\n[... END PORTION ...]\n\n{end}"
    else:
        sampled_content = full_content
    
    prompt = f"""You are a script analysis expert. Analyze the following script content and provide:

1. SUMMARY: A comprehensive summary of the entire script (2-3 paragraphs covering the main story, key events, and narrative arc).

2. PLOT: A detailed plot breakdown including:
   - Main plot points and story structure
   - Key narrative beats and turning points
   - Character arcs and relationships
   - Resolution and conclusion

3. SENTIMENT & PERSONAL OPINION: Provide your personal analysis and opinion about the script, including:
   - Overall emotional tone and sentiment (positive, negative, neutral, mixed)
   - Themes and messages conveyed
   - Strengths and weaknesses you observe
   - Your personal assessment of the script's quality, pacing, character development, dialogue, etc.
   - What works well and what could be improved
   - Overall impression and recommendation

Script content:
{sampled_content[:20000]}

Provide your analysis in the following format:

=== SUMMARY ===
[Your summary here]

=== PLOT ===
[Your plot breakdown here]

=== SENTIMENT & PERSONAL OPINION ===
[Your personal opinion and sentiment analysis here]"""

    response = llm.invoke([SystemMessage(content=prompt)])
    analysis_text = response.content
    
    # Parse the response to extract summary, plot, and sentiment
    summary = ""
    plot = ""
    sentiment = ""
    
    if "=== SUMMARY ===" in analysis_text:
        parts = analysis_text.split("=== SUMMARY ===")
        if len(parts) > 1:
            remaining = parts[1]
            if "=== PLOT ===" in remaining:
                summary = remaining.split("=== PLOT ===")[0].strip()
                remaining = remaining.split("=== PLOT ===")[1]
                if "=== SENTIMENT" in remaining:
                    plot = remaining.split("=== SENTIMENT")[0].strip()
                    sentiment = remaining.split("=== SENTIMENT")[1].replace("===", "").strip()
                else:
                    plot = remaining.strip()
            else:
                summary = remaining.strip()
    else:
        # If format not followed, use the whole response
        summary = analysis_text
        plot = analysis_text
        sentiment = analysis_text
    
    return {
        "script_summary": summary if summary else analysis_text,
        "script_plot": plot if plot else analysis_text,
        "script_sentiment": sentiment if sentiment else analysis_text,
        "current_step": "script_analyzed"
    }


def enrich_with_web_info(state: ScriptAnalysisState) -> dict:
    """Enrich characters and locations with web information."""
    print(f"[WORKFLOW] Enriching with web information...")
    
    # Extract character names from processed characters
    characters_text = ""
    if state.get("characters_list"):
        for char in state["characters_list"]:
            characters_text += char.get("raw_analysis", "")
    
    # Extract location names from processed locations
    locations_text = ""
    if state.get("locations_list"):
        for loc in state["locations_list"]:
            locations_text += loc.get("raw_analysis", "")
    
    # Use LLM to extract names for web search
    if characters_text:
        extract_names_prompt = f"""Extract all character names from this text. Return only the names, one per line:
{characters_text[:3000]}"""
        response = llm.invoke([SystemMessage(content=extract_names_prompt)])
        character_names = [name.strip() for name in response.content.split('\n') if name.strip() and len(name.strip()) < 50]
        
        # Enrich each character with web info
        enriched_characters = []
        for char_data in state.get("characters_list", []):
            char_text = char_data.get("raw_analysis", "")
            # Find character name in text
            for name in character_names[:10]:  # Limit to avoid too many searches
                if name.lower() in char_text.lower():
                    web_info = search_web_for_character.invoke({"character_name": name})
                    if web_info:
                        char_text += f"\n\n{web_info}"
                    else:
                        char_text += f"\n\n*web search* (empty - no information available)"
                    break
            enriched_characters.append({"raw_analysis": char_text})
        
        state["characters_list"] = enriched_characters
    
    if locations_text:
        extract_names_prompt = f"""Extract all location/scene names from this text. Return only the names, one per line:
{locations_text[:3000]}"""
        response = llm.invoke([SystemMessage(content=extract_names_prompt)])
        location_names = [name.strip() for name in response.content.split('\n') if name.strip() and len(name.strip()) < 50]
        
        # Enrich each location with web info
        enriched_locations = []
        for loc_data in state.get("locations_list", []):
            loc_text = loc_data.get("raw_analysis", "")
            # Find location name in text
            for name in location_names[:10]:  # Limit to avoid too many searches
                if name.lower() in loc_text.lower():
                    web_info = search_web_for_location.invoke({"location_name": name})
                    if web_info:
                        loc_text += f"\n\n{web_info}"
                    else:
                        loc_text += f"\n\n*web search* (empty - no information available)"
                    break
            enriched_locations.append({"raw_analysis": loc_text})
        
        state["locations_list"] = enriched_locations
    
    return {
        "current_step": "enriched"
    }


def generate_final_output(state: ScriptAnalysisState) -> dict:
    """Generate final formatted output based on user query."""
    print(f"[WORKFLOW] Generating final output...")
    
    query = state.get("user_query", "").lower()
    has_character = "character" in query
    has_location = "location" in query or "scene" in query
    has_summary = "summary" in query or "plot" in query or "sentiment" in query or "analyze" in query
    show_all = "all" in query or (not has_character and not has_location and not has_summary)
    
    output_parts = []
    
    # Add script summary/plot/sentiment section if requested
    if show_all or has_summary:
        output_parts.append("=" * 60)
        output_parts.append("SCRIPT SUMMARY & ANALYSIS")
        output_parts.append("=" * 60)
        
        if state.get("script_summary"):
            output_parts.append("\n--- SUMMARY ---\n")
            output_parts.append(state.get("script_summary", ""))
            output_parts.append("\n")
        
        if state.get("script_plot"):
            output_parts.append("\n--- PLOT ---\n")
            output_parts.append(state.get("script_plot", ""))
            output_parts.append("\n")
        
        if state.get("script_sentiment"):
            output_parts.append("\n--- SENTIMENT & PERSONAL OPINION ---\n")
            output_parts.append(state.get("script_sentiment", ""))
            output_parts.append("\n")
        
        if not state.get("script_summary") and not state.get("script_plot") and not state.get("script_sentiment"):
            output_parts.append("No script analysis available.")
        
        output_parts.append("\n" + "-" * 60 + "\n")
    
    # Add characters section if requested
    if show_all or has_character:
        if output_parts:
            output_parts.append("\n")
        output_parts.append("=" * 60)
        output_parts.append("CHARACTERS")
        output_parts.append("=" * 60)
        
        if state.get("characters_list"):
            for char_data in state["characters_list"]:
                output_parts.append(char_data.get("raw_analysis", ""))
                output_parts.append("\n" + "-" * 60 + "\n")
        else:
            output_parts.append("No characters found.")
    
    # Add locations section if requested
    if show_all or has_location:
        if output_parts:
            output_parts.append("\n")
        output_parts.append("=" * 60)
        output_parts.append("LOCATIONS / SCENES")
        output_parts.append("=" * 60)
        
        if state.get("locations_list"):
            for loc_data in state["locations_list"]:
                output_parts.append(loc_data.get("raw_analysis", ""))
                output_parts.append("\n" + "-" * 60 + "\n")
        else:
            output_parts.append("No locations found.")
    
    final_output = "\n".join(output_parts)
    
    return {
        "final_output": final_output,
        "current_step": "completed"
    }


# Routing removed - we'll always extract both and filter in output


# ============================================================================
# WORKFLOW DEFINITION
# ============================================================================

def build_workflow():
    """Build the LangGraph workflow - linear flow that always extracts both."""
    workflow = StateGraph(ScriptAnalysisState)
    
    # Add nodes
    workflow.add_node("initialize_document", initialize_document)
    workflow.add_node("analyze_script_summary", analyze_script_summary)
    workflow.add_node("extract_characters", extract_characters)
    workflow.add_node("extract_locations", extract_locations)
    workflow.add_node("process_characters", process_characters)
    workflow.add_node("process_locations", process_locations)
    workflow.add_node("enrich_with_web_info", enrich_with_web_info)
    workflow.add_node("generate_final_output", generate_final_output)
    
    # Linear workflow: initialize -> analyze script -> extract chars -> extract locs -> process chars -> process locs -> enrich -> output
    workflow.add_edge(START, "initialize_document")
    workflow.add_edge("initialize_document", "analyze_script_summary")
    workflow.add_edge("analyze_script_summary", "extract_characters")
    workflow.add_edge("extract_characters", "extract_locations")
    workflow.add_edge("extract_locations", "process_characters")
    workflow.add_edge("process_characters", "process_locations")
    workflow.add_edge("process_locations", "enrich_with_web_info")
    workflow.add_edge("enrich_with_web_info", "generate_final_output")
    workflow.add_edge("generate_final_output", END)
    
    return workflow.compile()


# ============================================================================
# MAIN CLI INTERFACE
# ============================================================================

def main():
    """Main CLI interface."""
    file_path = "./assets/script.pdf"
    if len(sys.argv) > 1:
        file_path = sys.argv[1]
    
    print("=" * 60)
    print("Script Analysis System (LangGraph Workflow)")
    print("=" * 60)
    print("\nInitializing workflow...")
    
    # Build workflow
    workflow = build_workflow()
    
    print("=" * 60)
    print("System Ready")
    print("=" * 60)
    print("\nThis system analyzes PDF scripts to extract:")
    print("  • Script Summary: comprehensive overview of the entire script")
    print("  • Plot: detailed plot breakdown and narrative structure")
    print("  • Sentiment: agent's personal opinion and sentiment analysis")
    print("  • Characters: personality, sentiments, role, web information")
    print("  • Locations/Scenes: descriptions, events, web information")
    print("\nCommands:")
    print("  - 'summary' or 'analyze script' - get summary, plot, and sentiment")
    print("  - 'list characters' or 'characters'")
    print("  - 'list locations' or 'locations'")
    print("  - 'list all' or 'all' - get everything")
    print("  - 'quit' or 'exit'")
    print("\n" + "-" * 60 + "\n")
    
    while True:
        try:
            user_input = input("Enter your request (or 'quit'): ").strip()
            
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("Goodbye!")
                break
            
            if not user_input:
                continue
            
            print("\n" + "=" * 60)
            print("Processing...")
            print("=" * 60 + "\n")
            
            # Initialize state
            initial_state = {
                "file_path": file_path,
                "user_query": user_input,
                "vector_store": None,
                "embeddings": None,
                "all_documents": [],
                "document_initialized": False,
                "characters_raw": "",
                "locations_raw": "",
                "characters_list": [],
                "locations_list": [],
                "script_summary": "",
                "script_plot": "",
                "script_sentiment": "",
                "messages": [],
                "final_output": "",
                "current_step": "start"
            }
            
            # Run workflow
            result = workflow.invoke(initial_state)
            
            # Display output
            print("\n" + "=" * 60)
            print("RESULT")
            print("=" * 60)
            print(result.get("final_output", "No output generated."))
            print("=" * 60 + "\n")
            
        except KeyboardInterrupt:
            print("\n\nInterrupted. Goodbye!")
            break
        except Exception as e:
            print(f"\nError: {str(e)}\n")
            import traceback
            traceback.print_exc()


if __name__ == "__main__":
    main()
