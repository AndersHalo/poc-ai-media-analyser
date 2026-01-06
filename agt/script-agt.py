"""
Script Analysis Agent - LangGraph Workflow
Analyzes PDF scripts to extract places, characters, and generate summaries.
"""

import json
import os
import sys
from pathlib import Path
from typing import TypedDict, Annotated, Sequence, List, Dict, Any, Optional
from operator import add

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from dotenv import load_dotenv
from pypdf import PdfReader
from pydantic import BaseModel, Field

# Add parent directory to path to import config
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import get_llm, get_embeddings, print_config_info

# Load environment variables
load_dotenv()

# Initialize LLM and embeddings using configuration
llm = get_llm(temperature=0.5)
embeddings = get_embeddings()


# Pydantic models for structured output
class PlaceMetadata(BaseModel):
    """Metadata for a place"""
    atmosphere: Optional[str] = None
    mood: Optional[str] = None
    significance: Optional[str] = None


class Place(BaseModel):
    """A place/location in the script"""
    name: str = Field(description="The name or description of the place")
    hour: str = Field(description="Time of day when scenes occur (e.g., 'morning', 'afternoon', 'night', 'dawn')")
    int_ext: str = Field(description="Whether it's interior ('INT') or exterior ('EXT')")
    characters_involved: List[str] = Field(description="List of character names who appear in scenes at this place")
    plot_description: str = Field(description="Description of the scenes and plot events that occur at this place")
    metadata: Optional[PlaceMetadata] = Field(default=None, description="Additional metadata")


class CharacterMetadata(BaseModel):
    """Metadata for a character"""
    age: Optional[str] = None
    occupation: Optional[str] = None
    relationships: Optional[str] = None


class Character(BaseModel):
    """A character in the script"""
    name: str = Field(description="The character's name")
    personality: str = Field(description="Description of their personality traits and characteristics")
    sentiments: str = Field(description="Emotional states, feelings, or sentiments expressed by or about this character")
    physical_description: str = Field(description="Physical appearance details (height, build, features, etc.)")
    looking: str = Field(description="Description of their clothing, accessories, and overall appearance/style")
    personal_opinion: str = Field(description="Analysis and opinion about this character (their role, significance, development)")
    metadata: Optional[CharacterMetadata] = Field(default=None, description="Additional metadata")


class PlacesList(BaseModel):
    """List of places"""
    places: List[Place] = Field(description="List of all places/locations in the script")


class CharactersList(BaseModel):
    """List of characters"""
    characters: List[Character] = Field(description="List of all characters in the script")


class SummaryData(BaseModel):
    """Summary data for the script"""
    summary: str = Field(description="A concise summary of the script's main plot and themes (3-4 sentences)")
    sentiment: str = Field(description="Overall sentiment or tone of the script (e.g., 'dramatic', 'comedic', 'dark', 'uplifting')")
    personality: str = Field(description="Overall personality or character of the script (2-3 sentences describing the style and tone)")
    coreIdeas: List[str] = Field(description="Array of 3-5 core ideas or themes present in the script")
    opinion: str = Field(description="Thoughtful opinion and analysis of the script (2-3 sentences)")


class ScriptAnalysisState(TypedDict):
    """State for the script analysis workflow"""
    script_file_path: str  # Path to the PDF file
    script_text: str
    script_name: str
    output_dir: str  # Output directory path
    messages: Annotated[Sequence[BaseMessage], add_messages]
    vectorstore: Any  # MemoryVectorStore
    places: List[Dict[str, Any]]  # Python data structure from LLM
    characters: List[Dict[str, Any]]  # Python data structure from LLM
    summary_data: Dict[str, Any]  # Python data structure from LLM
    current_node: str


def read_pdf_script(file_path: Path) -> str:
    """Read text content from a PDF file"""
    try:
        reader = PdfReader(file_path)
        text = ""
        for page in reader.pages:
            text += page.extract_text() + "\n"
        return text
    except Exception as e:
        raise Exception(f"Error reading PDF {file_path}: {e}")


def create_vectorstore(text: str) -> InMemoryVectorStore:
    """Create a vectorstore from script text using embeddings"""
    print("  [Node] Creating embeddings and vectorstore...")
    
    # Split text into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
    )
    chunks = text_splitter.split_text(text)
    
    # Create vectorstore
    vectorstore = InMemoryVectorStore.from_texts(chunks, embeddings)
    
    return vectorstore


def initialize_script(state: ScriptAnalysisState) -> ScriptAnalysisState:
    """Initialize script processing: read PDF and create vectorstore"""
    print("  [Node] Initializing script processing...")
    
    script_file_path = state.get("script_file_path")
    if script_file_path is None:
        print("  [Error] No script_file_path in state")
        return state
    
    script_file = Path(script_file_path)
    
    # Read PDF script
    print("  [Step] Reading PDF...")
    script_text = read_pdf_script(script_file)
    
    if not script_text.strip():
        print(f"  ✗ Error: No text extracted from {script_file.name}")
        return state
    
    print(f"  ✓ Extracted {len(script_text)} characters from PDF")
    
    # Create vectorstore for embeddings
    vectorstore = create_vectorstore(script_text)
    print("  ✓ Vectorstore created")
    
    # Get script name (without extension)
    script_name = script_file.stem
    
    return {
        **state,
        "script_text": script_text,
        "script_name": script_name,
        "vectorstore": vectorstore
    }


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


def extract_places(state: ScriptAnalysisState) -> ScriptAnalysisState:
    """Extract places from the script using structured output and state accumulation"""
    print("  [Node] Extracting places...")
    
    vectorstore = state.get("vectorstore")
    messages = list(state.get("messages", []))
    existing_places = state.get("places", [])  # Get existing places from state
    
    # Get relevant context about places from vectorstore
    places_context = get_relevant_context(vectorstore, "INT EXT places locations settings scenes", k=10)
    
    # Use structured output LLM
    structured_llm = llm.with_structured_output(PlacesList)
    
    # Include existing places in prompt to avoid duplicates and provide context
    existing_places_info = ""
    if existing_places:
        existing_places_info = f"\n\nAlready extracted places (do not duplicate):\n" + "\n".join([
            f"- {p.get('name', 'Unknown')}" for p in existing_places[:5]
        ])
    
    # Create prompt using context from vectorstore (memory state)
    prompt = f"""Analyze the script and extract all places/locations.

Relevant context about places from the script:
{places_context if places_context else "No specific context found."}
{existing_places_info}

Extract all places/locations mentioned in the script. For each place, provide:
- name: The name or description of the place
- hour: Time of day when scenes occur (e.g., "morning", "afternoon", "night", "dawn")
- int_ext: Whether it's interior ("INT") or exterior ("EXT")
- characters_involved: List of character names who appear in scenes at this place
- plot_description: Detailed description of the scenes and plot events that occur at this place
- metadata: Any other useful information (atmosphere, mood, significance, etc.) - optional

If information is not available, use "Not specified" or "Unknown" but still include the field."""
    
    try:
        # Get structured output directly - no parsing needed!
        result = structured_llm.invoke(prompt)
        places_data = result.places if hasattr(result, 'places') else []
        
        # Convert Pydantic models to dicts for state storage
        new_places = []
        existing_names = {p.get('name', '').lower() for p in existing_places}  # Track existing names
        
        for place in places_data:
            place_dict = place.model_dump()
            # Ensure characters_involved is a list
            if not isinstance(place_dict.get("characters_involved"), list):
                place_dict["characters_involved"] = [place_dict.get("characters_involved")] if place_dict.get("characters_involved") else []
            # Ensure metadata is a dict
            if place_dict.get("metadata") is None:
                place_dict["metadata"] = {}
            
            # Only add if not already in state (avoid duplicates)
            place_name = place_dict.get('name', '').lower()
            if place_name and place_name not in existing_names:
                new_places.append(place_dict)
                existing_names.add(place_name)
        
        # Accumulate: merge existing places with new ones
        validated_places = existing_places + new_places
        
        # Add to messages for state tracking
        response_msg = HumanMessage(content=f"Extracted {len(new_places)} new places (total: {len(validated_places)})")
        messages.append(response_msg)
        
    except Exception as e:
        print(f"  [Error] Failed to extract places: {e}")
        import traceback
        traceback.print_exc()
        # Keep existing places if extraction fails
        validated_places = existing_places
        # Fallback: try without structured output
        try:
            response = llm.invoke(prompt)
            messages.append(response)
        except:
            pass
    
    return {
        **state,
        "messages": messages,
        "places": validated_places,
        "current_node": "places"
    }


def extract_characters(state: ScriptAnalysisState) -> ScriptAnalysisState:
    """Extract characters from the script using structured output and state accumulation"""
    print("  [Node] Extracting characters...")
    
    vectorstore = state.get("vectorstore")
    messages = list(state.get("messages", []))
    existing_characters = state.get("characters", [])  # Get existing characters from state
    existing_places = state.get("places", [])  # Use places data from state for context
    
    # Get relevant context about characters from vectorstore
    characters_context = get_relevant_context(vectorstore, "characters people persons dialogue", k=10)
    
    # Use structured output LLM
    structured_llm = llm.with_structured_output(CharactersList)
    
    # Include existing characters and places in prompt for better context
    existing_characters_info = ""
    if existing_characters:
        existing_characters_info = f"\n\nAlready extracted characters (do not duplicate):\n" + "\n".join([
            f"- {c.get('name', 'Unknown')}" for c in existing_characters[:5]
        ])
    
    places_info = ""
    if existing_places:
        # Extract character names from places to help identify characters
        all_character_names = set()
        for place in existing_places:
            chars_in_place = place.get('characters_involved', [])
            if isinstance(chars_in_place, list):
                all_character_names.update(chars_in_place)
        if all_character_names:
            places_info = f"\n\nCharacters mentioned in places: {', '.join(list(all_character_names)[:10])}"
    
    # Create prompt using context from vectorstore (memory state)
    prompt = f"""Analyze the script and extract all characters.

Relevant context about characters from the script:
{characters_context if characters_context else "No specific context found."}
{existing_characters_info}
{places_info}

Extract all characters mentioned in the script. For each character, provide:
- name: The character's name
- personality: Description of their personality traits and characteristics (at least 2-3 sentences)
- sentiments: Emotional states, feelings, or sentiments expressed by or about this character (describe their emotional journey)
- physical_description: Physical appearance details (height, build, features, etc.) - be specific
- looking: Description of their clothing, accessories, and overall appearance/style (describe what they wear)
- personal_opinion: Your analysis and opinion about this character (their role, significance, development) - 2-3 sentences
- metadata: Any other useful information (age, occupation, relationships, etc.) - optional

If information is not available, use "Not specified" or "Unknown" but still include the field."""
    
    try:
        # Get structured output directly - no parsing needed!
        result = structured_llm.invoke(prompt)
        characters_data = result.characters if hasattr(result, 'characters') else []
        
        # Convert Pydantic models to dicts for state storage
        new_characters = []
        existing_names = {c.get('name', '').lower() for c in existing_characters}  # Track existing names
        
        for char in characters_data:
            char_dict = char.model_dump()
            # Ensure metadata is a dict
            if char_dict.get("metadata") is None:
                char_dict["metadata"] = {}
            
            # Only add if not already in state (avoid duplicates)
            char_name = char_dict.get('name', '').lower()
            if char_name and char_name not in existing_names:
                new_characters.append(char_dict)
                existing_names.add(char_name)
        
        # Accumulate: merge existing characters with new ones
        validated_characters = existing_characters + new_characters
        
        # Add to messages for state tracking
        response_msg = HumanMessage(content=f"Extracted {len(new_characters)} new characters (total: {len(validated_characters)})")
        messages.append(response_msg)
        
    except Exception as e:
        print(f"  [Error] Failed to extract characters: {e}")
        import traceback
        traceback.print_exc()
        # Keep existing characters if extraction fails
        validated_characters = existing_characters
        # Fallback: try without structured output
        try:
            response = llm.invoke(prompt)
            messages.append(response)
        except:
            pass
    
    return {
        **state,
        "messages": messages,
        "characters": validated_characters,
        "current_node": "characters"
    }


def generate_summary(state: ScriptAnalysisState) -> ScriptAnalysisState:
    """Generate summary from places and characters data using structured output"""
    print("  [Node] Generating summary...")
    
    places = state.get("places", [])
    characters = state.get("characters", [])
    messages = list(state.get("messages", []))
    
    # Prepare data for summary generation from state (Python data structures)
    places_summary = "\n".join([
        f"- {place.get('name', 'Unknown')}: {place.get('plot_description', 'No description')[:100]}..."
        for place in places[:10]  # Limit to first 10 for prompt size
    ])
    characters_summary = "\n".join([
        f"- {char.get('name', 'Unknown')}: {char.get('personality', 'No description')[:100]}..."
        for char in characters[:10]  # Limit to first 10 for prompt size
    ])
    
    # Use structured output LLM
    structured_llm = llm.with_structured_output(SummaryData)
    
    # Create prompt using data from state (Python data structures)
    prompt = f"""Based on the extracted places and characters from the script (stored in state), generate a comprehensive analysis:

PLACES:
{places_summary if places_summary else "No places extracted."}

CHARACTERS:
{characters_summary if characters_summary else "No characters extracted."}

Generate a comprehensive analysis including:
- summary: A concise summary of the script's main plot and themes (3-4 sentences)
- sentiment: Overall sentiment or tone of the script (e.g., "dramatic", "comedic", "dark", "uplifting")
- personality: Overall personality or character of the script (2-3 sentences describing the style and tone)
- coreIdeas: Array of 3-5 core ideas or themes present in the script
- opinion: Your thoughtful opinion and analysis of the script (2-3 sentences)"""
    
    try:
        # Get structured output directly - no parsing needed!
        summary_data = structured_llm.invoke(prompt)
        
        # Convert Pydantic model to dict for state storage
        summary_dict = summary_data.model_dump()
        
        # Add to messages for state tracking
        response_msg = HumanMessage(content="Generated summary analysis")
        messages.append(response_msg)
        
    except Exception as e:
        print(f"  [Error] Failed to generate summary: {e}")
        import traceback
        traceback.print_exc()
        # Fallback to default structure
        summary_dict = {
            "summary": "",
            "sentiment": "",
            "personality": "",
            "coreIdeas": [],
            "opinion": ""
        }
        try:
            response = llm.invoke(prompt)
            messages.append(response)
        except:
            pass
    
    return {
        **state,
        "messages": messages,
        "summary_data": summary_dict,
        "current_node": "summary"
    }


def create_places_subgraph():
    """Create a subgraph for places extraction"""
    places_graph = StateGraph(ScriptAnalysisState)
    places_graph.add_node("extract_places", extract_places)
    places_graph.set_entry_point("extract_places")
    places_graph.add_edge("extract_places", END)
    return places_graph.compile()


def create_characters_subgraph():
    """Create a subgraph for characters extraction"""
    characters_graph = StateGraph(ScriptAnalysisState)
    characters_graph.add_node("extract_characters", extract_characters)
    characters_graph.set_entry_point("extract_characters")
    characters_graph.add_edge("extract_characters", END)
    return characters_graph.compile()


def create_workflow():
    """Create the LangGraph workflow with subgraphs"""
    workflow = StateGraph(ScriptAnalysisState)
    
    # Create subgraphs
    places_subgraph = create_places_subgraph()
    characters_subgraph = create_characters_subgraph()
    
    # Add initialization node
    workflow.add_node("initialize", initialize_script)
    
    # Add subgraphs as nodes
    workflow.add_node("places", places_subgraph)
    workflow.add_node("characters", characters_subgraph)
    
    # Add processing nodes
    workflow.add_node("summary", generate_summary)
    
    # Add write nodes (these convert to JSON only at the end)
    workflow.add_node("write_places", write_places_file)
    workflow.add_node("write_characters", write_characters_file)
    workflow.add_node("write_summary", write_summary_file)
    
    # Set entry point
    workflow.set_entry_point("initialize")
    
    # Define flow: initialize -> places (subgraph) -> characters (subgraph) -> summary -> write nodes -> END
    workflow.add_edge("initialize", "places")
    workflow.add_edge("places", "characters")
    workflow.add_edge("characters", "summary")
    workflow.add_edge("summary", "write_places")
    workflow.add_edge("write_places", "write_characters")
    workflow.add_edge("write_characters", "write_summary")
    workflow.add_edge("write_summary", END)
    
    return workflow.compile()


def write_places_file(state: ScriptAnalysisState) -> ScriptAnalysisState:
    """Read places from state, convert to JSON and write to file"""
    print("  [Node] Writing places to file...")
    
    places = state.get("places", [])
    script_name = state.get("script_name", "unknown")
    output_dir = state.get("output_dir")
    
    if output_dir is None:
        print("  [Warning] No output_dir in state, skipping file write")
        return state
    
    output_path = Path(output_dir) / script_name / "places.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Convert Python data structure to JSON only here
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(places, f, indent=2, ensure_ascii=False)
    
    print(f"  ✓ Written {len(places)} places to {output_path}")
    
    return state


def write_characters_file(state: ScriptAnalysisState) -> ScriptAnalysisState:
    """Read characters from state, convert to JSON and write to file"""
    print("  [Node] Writing characters to file...")
    
    characters = state.get("characters", [])
    script_name = state.get("script_name", "unknown")
    output_dir = state.get("output_dir")
    
    if output_dir is None:
        print("  [Warning] No output_dir in state, skipping file write")
        return state
    
    output_path = Path(output_dir) / script_name / "characters.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Convert Python data structure to JSON only here
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(characters, f, indent=2, ensure_ascii=False)
    
    print(f"  ✓ Written {len(characters)} characters to {output_path}")
    
    return state


def write_summary_file(state: ScriptAnalysisState) -> ScriptAnalysisState:
    """Read summary_data from state, convert to JSON and write to file"""
    print("  [Node] Writing summary to file...")
    
    summary_data = state.get("summary_data", {})
    script_name = state.get("script_name", "unknown")
    output_dir = state.get("output_dir")
    
    if output_dir is None:
        print("  [Warning] No output_dir in state, skipping file write")
        return state
    
    output_path = Path(output_dir) / script_name / "summary.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Convert Python data structure to JSON only here
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(summary_data, f, indent=2, ensure_ascii=False)
    
    print(f"  ✓ Written summary to {output_path}")
    
    return state


def process_scripts(scripts_dir: Path, output_dir: Path):
    """Process all PDF script files in the directory"""
    scripts_dir = Path(scripts_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Find all PDF files
    script_files = list(scripts_dir.glob("*.pdf"))
    
    if not script_files:
        print(f"No PDF files found in {scripts_dir}")
        return
    
    print(f"Found {len(script_files)} script file(s) to process\n")
    
    # Create workflow
    workflow = create_workflow()
    
    # Process each script
    for i, script_file in enumerate(script_files, 1):
        print(f"[{i}/{len(script_files)}] Processing: {script_file.name}")
        
        try:
            # Initialize state with file path (all processing happens in workflow)
            initial_state: ScriptAnalysisState = {
                "script_file_path": str(script_file),
                "script_text": "",
                "script_name": "",
                "output_dir": str(output_dir),
                "messages": [],
                "vectorstore": None,
                "places": [],
                "characters": [],
                "summary_data": {},
                "current_node": ""
            }
            
            # Run workflow (all processing and writing happens in the workflow)
            print("\n  [Workflow] Starting analysis workflow...")
            result = workflow.invoke(initial_state)
            
            print(f"\n  ✓ Analysis complete:")
            print(f"    - Places: {len(result.get('places', []))} found")
            print(f"    - Characters: {len(result.get('characters', []))} found")
            print(f"    - Files written to: {output_dir / result.get('script_name', 'unknown')}")
            print(f"      * places.json")
            print(f"      * characters.json")
            print(f"      * summary.json\n")
            
        except Exception as e:
            print(f"  ✗ Error processing {script_file.name}: {e}\n")
            import traceback
            traceback.print_exc()
            continue
    
    print("All scripts processed!")


def main():
    """Main entry point"""
    # Print configuration
    print_config_info()
    
    # Get paths
    project_root = Path(__file__).parent.parent
    scripts_dir = project_root / "assets" / "scripts"
    output_dir = project_root / "assets" / "scripts" / "output"
    
    print("=" * 60)
    print("Script Analysis Agent - LangGraph Workflow")
    print("=" * 60)
    print(f"Scripts directory: {scripts_dir}")
    print(f"Output directory: {output_dir}\n")
    
    # Process scripts
    process_scripts(scripts_dir, output_dir)


if __name__ == "__main__":
    main()

