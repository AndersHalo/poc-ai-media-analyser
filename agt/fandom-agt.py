"""
Fandom Analysis Agent - LangGraph Workflow
Analyzes JSON input files to identify entertainment assets and generate comprehensive fandom descriptions.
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

# Initialize Tavily search tool
tavily_search = TavilySearch(max_results=5)


# Pydantic models for structured output
class IdentityData(BaseModel):
    """Identity information for the fandom"""
    core_values: List[str] = Field(description="List of core values that define the fandom")
    symbols: str = Field(description="Key symbols, icons, or visual elements associated with the fandom")
    self_identification: str = Field(description="How members of this fandom identify themselves (2-3 sentences)")


class GenderDistribution(BaseModel):
    """Gender distribution in the fandom"""
    male: Optional[str] = Field(default="Not specified", description="Percentage or description of male members")
    female: Optional[str] = Field(default="Not specified", description="Percentage or description of female members")
    other: Optional[str] = Field(default="Not specified", description="Percentage or description of other/non-binary members")


class DemographicsData(BaseModel):
    """Demographics information for the fandom"""
    age_ranges: List[str] = Field(description="List of age ranges that represent the fandom (e.g., '18-25', '25-35', 'all ages')")
    geographical_distribution: List[str] = Field(description="List of regions or countries where the fandom is prominent")
    gender_distribution: GenderDistribution = Field(description="Gender distribution breakdown")


class InterestsData(BaseModel):
    """Interests information for the fandom"""
    main_topics: List[str] = Field(description="List of main topics or themes the fandom discusses")
    favorite_eras: List[str] = Field(description="List of favorite time periods, eras, or story arcs")
    popular_characters: List[str] = Field(description="List of popular characters within the fandom")
    social_media: List[str] = Field(description="List of social media platforms or communities where the fandom is active")


class MainTopicIdentification(BaseModel):
    """Main topic/entertainment asset identification"""
    name: str = Field(description="Name of the main entertainment asset (movie, TV show, book, game, etc.)")
    franchise: str = Field(description="The franchise or series this asset belongs to")
    description: str = Field(description="Brief description of what this entertainment asset is about (2-3 sentences)")


class FandomData(BaseModel):
    """Complete fandom description"""
    name: str = Field(description="Name of the fandom")
    franchise: str = Field(description="The franchise or series this fandom is about")
    personality: str = Field(description="Overall personality and characteristics of the fandom (3-4 sentences)")
    created_at: str = Field(description="Timestamp when this fandom description was created")
    identity: IdentityData = Field(description="Identity information")
    demographics: DemographicsData = Field(description="Demographics information")
    interests: InterestsData = Field(description="Interests information")


class FandomAnalysisState(TypedDict):
    """State for the fandom analysis workflow"""
    input_file_path: str  # Path to the input JSON file (legacy, not used)
    input_file_paths: List[Path]  # List of paths to all input JSON files
    input_data: Dict[str, Any]  # Metadata about input files
    main_topic: Dict[str, Any]  # Identified main topic
    web_search_results: str  # Results from Tavily search
    messages: Annotated[Sequence[BaseMessage], add_messages]
    vectorstore: Any  # InMemoryVectorStore
    identity: Dict[str, Any]  # Identity data
    demographics: Dict[str, Any]  # Demographics data
    interests: Dict[str, Any]  # Interests data
    fandom_data: Dict[str, Any]  # Complete fandom data
    explanations: Dict[str, Any]  # Explanation metadata for each extraction step
    output_dir: str  # Output directory path
    current_node: str


def read_input_file(file_path: Path) -> dict:
    """Read JSON input file"""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return json.load(f)
    except Exception as e:
        raise Exception(f"Error reading JSON file {file_path}: {e}")


def create_vectorstore_from_data(data: dict) -> InMemoryVectorStore:
    """Create a vectorstore from input data using embeddings"""
    print("  [Node] Creating embeddings and vectorstore...")
    
    # Convert JSON data to text for embedding
    text_content = json.dumps(data, indent=2)
    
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


def create_vectorstore_from_multiple_files(file_paths: List[Path]) -> InMemoryVectorStore:
    """Create a vectorstore from multiple JSON files"""
    print("  [Node] Creating embeddings and vectorstore from multiple files...")
    
    all_chunks = []
    
    for file_path in file_paths:
        try:
            data = read_input_file(file_path)
            # Convert JSON data to text for embedding
            text_content = json.dumps(data, indent=2)
            
            # Add file context to the text
            text_with_context = f"File: {file_path.name}\n{text_content}"
            
            # Split text into chunks
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=1000,
                chunk_overlap=200,
                length_function=len,
            )
            chunks = text_splitter.split_text(text_with_context)
            all_chunks.extend(chunks)
            
        except Exception as e:
            print(f"  [Warning] Error processing {file_path.name}: {e}")
            continue
    
    if not all_chunks:
        raise Exception("No chunks created from input files")
    
    # Create vectorstore with all chunks
    vectorstore = InMemoryVectorStore.from_texts(all_chunks, embeddings)
    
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


def initialize_fandom(state: FandomAnalysisState) -> FandomAnalysisState:
    """Initialize fandom processing: create vectorstore from all input files"""
    print("  [Node] Initializing fandom processing...")
    
    # Get list of input file paths
    input_file_paths = state.get("input_file_paths", [])
    
    if not input_file_paths:
        print("  [Error] No input_file_paths in state")
        return state
    
    print(f"  [Step] Creating vectorstore from {len(input_file_paths)} file(s)...")
    
    # Create vectorstore from all files
    vectorstore = create_vectorstore_from_multiple_files(input_file_paths)
    print(f"  [OK] Vectorstore created with content from {len(input_file_paths)} file(s)")
    
    # Store a simple representation of input data for reference (not used for processing)
    input_data = {
        "source_files": [str(p) for p in input_file_paths],
        "total_files": len(input_file_paths)
    }
    
    return {
        **state,
        "input_data": input_data,
        "vectorstore": vectorstore
    }


def identify_main_topic(state: FandomAnalysisState) -> FandomAnalysisState:
    """Identify the main entertainment asset/topic from input data"""
    print("  [Node] Identifying main topic...")
    
    input_data = state.get("input_data", {})
    vectorstore = state.get("vectorstore")
    messages = list(state.get("messages", []))
    
    # Get relevant context about the main topic
    search_query = "main topic entertainment asset movie TV show book game franchise"
    topic_context = get_relevant_context(vectorstore, search_query, k=10)
    
    # Use structured output LLM
    structured_llm = llm.with_structured_output(MainTopicIdentification)
    
    total_files = input_data.get("total_files", 1)
    
    prompt = f"""Analyze the content from {total_files} JSON file(s) and identify the main entertainment asset (movie, TV show, book, game, etc.) that this content is about.

The content has been loaded from multiple JSON files. Use the relevant context below which contains information from all files.

Relevant context from all files:
{topic_context if topic_context else "No specific context found."}

Identify:
- name: The name of the main entertainment asset
- franchise: The franchise or series this asset belongs to
- description: A brief description of what this entertainment asset is about (2-3 sentences)

If the data contains multiple topics, identify the PRIMARY or most prominent one based on all the files combined."""
    
    explanations = state.get("explanations", {})
    
    try:
        result = structured_llm.invoke(prompt)
        main_topic = result.model_dump()
        
        # Store explanation metadata
        explanations["main_topic"] = {
            "search_query": search_query,
            "context_used": topic_context[:2000] if topic_context else "No context found",  # Store first 2000 chars
            "context_length": len(topic_context) if topic_context else 0,
            "total_files": total_files
        }
        
        response_msg = HumanMessage(content=f"Identified main topic: {main_topic.get('name', 'Unknown')}")
        messages.append(response_msg)
        
        print(f"  [OK] Identified main topic: {main_topic.get('name', 'Unknown')}")
        
    except Exception as e:
        print(f"  [Error] Failed to identify main topic: {e}")
        import traceback
        traceback.print_exc()
        main_topic = {
            "name": "Unknown",
            "franchise": "Unknown",
            "description": "Could not identify the main topic"
        }
        explanations["main_topic"] = {
            "search_query": search_query,
            "context_used": topic_context[:2000] if topic_context else "No context found",
            "error": str(e)
        }
        try:
            response = llm.invoke(prompt)
            messages.append(response)
        except:
            pass
    
    return {
        **state,
        "messages": messages,
        "main_topic": main_topic,
        "explanations": explanations,
        "current_node": "identify_main_topic"
    }


def search_web_info(state: FandomAnalysisState) -> FandomAnalysisState:
    """Use Tavily to search for additional information about the main topic"""
    print("  [Node] Searching web for additional information...")
    
    main_topic = state.get("main_topic", {})
    topic_name = main_topic.get("name", "")
    franchise = main_topic.get("franchise", "")
    
    if not topic_name or topic_name == "Unknown":
        print("  [Warning] No valid topic name, skipping web search")
        return {
            **state,
            "web_search_results": "",
            "current_node": "search_web"
        }
    
    # Create search query
    search_query = f"{topic_name} {franchise} fandom fan community"
    
    try:
        print(f"  [Step] Searching for: {search_query}")
        search_response = tavily_search.invoke(search_query)
        
        # TavilySearch returns a dict with 'results' key containing the list of results
        search_results = search_response.get("results", []) if isinstance(search_response, dict) else []
        
        # Format search results as text
        web_info = []
        for result in search_results:
            title = result.get("title", "")
            content = result.get("content", "")
            url = result.get("url", "")
            web_info.append(f"Title: {title}\nContent: {content[:500]}...\nURL: {url}\n")
        
        web_search_results = "\n\n".join(web_info)
        print(f"  [OK] Retrieved {len(search_results)} search results")
        
    except Exception as e:
        error_msg = str(e)
        print(f"  [Warning] Web search failed: {error_msg}")
        import traceback
        print(f"  [Error Details] {traceback.format_exc()}")
        web_search_results = f"[Web search error: {error_msg}]"
    
    return {
        **state,
        "web_search_results": web_search_results,
        "current_node": "search_web"
    }


def extract_identity(state: FandomAnalysisState) -> FandomAnalysisState:
    """Extract identity information (core values, symbols, self-identification)"""
    print("  [Node] Extracting identity information...")
    
    input_data = state.get("input_data", {})
    main_topic = state.get("main_topic", {})
    web_search_results = state.get("web_search_results", "")
    vectorstore = state.get("vectorstore")
    messages = list(state.get("messages", []))
    
    # Get relevant context
    search_query = "values beliefs symbols identity community culture"
    identity_context = get_relevant_context(vectorstore, search_query, k=10)
    
    # Use structured output LLM
    structured_llm = llm.with_structured_output(IdentityData)
    
    total_files = input_data.get("total_files", 1)
    
    prompt = f"""Based on the content from {total_files} JSON file(s) about {main_topic.get('name', 'the entertainment asset')}, extract identity information about the fandom.

The content has been loaded from multiple JSON files. Use the relevant context below which contains information from all files.

Web Search Results:
{web_search_results[:1500] if web_search_results else "No additional web information available."}

Relevant context from all files:
{identity_context if identity_context else "No specific context found."}

Extract:
- core_values: List of core values that define this fandom (what they believe in, what matters to them) - consider all files
- symbols: Key symbols, icons, or visual elements associated with this fandom - consider all files
- self_identification: How members of this fandom identify themselves (2-3 sentences describing their community identity) - consider all files

Be specific and detailed based on all available information from all files."""
    
    explanations = state.get("explanations", {})
    
    try:
        result = structured_llm.invoke(prompt)
        identity = result.model_dump()
        
        # Store explanation metadata
        explanations["identity"] = {
            "search_query": search_query,
            "context_used": identity_context[:2000] if identity_context else "No context found",
            "context_length": len(identity_context) if identity_context else 0,
            "web_search_used": bool(web_search_results),
            "web_search_length": len(web_search_results) if web_search_results else 0
        }
        
        response_msg = HumanMessage(content="Extracted identity information")
        messages.append(response_msg)
        
        print("  [OK] Extracted identity information")
        
    except Exception as e:
        print(f"  [Error] Failed to extract identity: {e}")
        import traceback
        traceback.print_exc()
        identity = {
            "core_values": [],
            "symbols": "Not specified",
            "self_identification": "Not specified"
        }
        explanations["identity"] = {
            "search_query": search_query,
            "context_used": identity_context[:2000] if identity_context else "No context found",
            "error": str(e)
        }
        try:
            response = llm.invoke(prompt)
            messages.append(response)
        except:
            pass
    
    return {
        **state,
        "messages": messages,
        "identity": identity,
        "explanations": explanations,
        "current_node": "extract_identity"
    }


def extract_demographics(state: FandomAnalysisState) -> FandomAnalysisState:
    """Extract demographics information (age ranges, geographical distribution, gender)"""
    print("  [Node] Extracting demographics information...")
    
    input_data = state.get("input_data", {})
    main_topic = state.get("main_topic", {})
    web_search_results = state.get("web_search_results", "")
    vectorstore = state.get("vectorstore")
    messages = list(state.get("messages", []))
    
    # Get relevant context
    search_query = "age demographics gender location geography distribution audience"
    demographics_context = get_relevant_context(vectorstore, search_query, k=10)
    
    # Use structured output LLM
    structured_llm = llm.with_structured_output(DemographicsData)
    
    total_files = input_data.get("total_files", 1)
    
    prompt = f"""Based on the content from {total_files} JSON file(s) about {main_topic.get('name', 'the entertainment asset')}, extract demographics information about the fandom.

The content has been loaded from multiple JSON files. Use the relevant context below which contains information from all files.

Web Search Results:
{web_search_results[:1500] if web_search_results else "No additional web information available."}

Relevant context from all files:
{demographics_context if demographics_context else "No specific context found."}

Extract:
- age_ranges: List of age ranges that represent this fandom (e.g., "18-25", "25-35", "all ages", "teens and adults") - consider all files
- geographical_distribution: List of regions or countries where this fandom is prominent - consider all files
- gender_distribution: Breakdown of gender distribution (male, female, other) - provide percentages or descriptions - consider all files

If specific data is not available, make reasonable inferences based on all content from all files."""
    
    explanations = state.get("explanations", {})
    
    try:
        result = structured_llm.invoke(prompt)
        demographics = result.model_dump()
        
        # Store explanation metadata
        explanations["demographics"] = {
            "search_query": search_query,
            "context_used": demographics_context[:2000] if demographics_context else "No context found",
            "context_length": len(demographics_context) if demographics_context else 0,
            "web_search_used": bool(web_search_results),
            "web_search_length": len(web_search_results) if web_search_results else 0
        }
        
        response_msg = HumanMessage(content="Extracted demographics information")
        messages.append(response_msg)
        
        print("  [OK] Extracted demographics information")
        
    except Exception as e:
        print(f"  [Error] Failed to extract demographics: {e}")
        import traceback
        traceback.print_exc()
        demographics = {
            "age_ranges": [],
            "geographical_distribution": [],
            "gender_distribution": {
                "male": "Not specified",
                "female": "Not specified",
                "other": "Not specified"
            }
        }
        explanations["demographics"] = {
            "search_query": search_query,
            "context_used": demographics_context[:2000] if demographics_context else "No context found",
            "error": str(e)
        }
        try:
            response = llm.invoke(prompt)
            messages.append(response)
        except:
            pass
    
    return {
        **state,
        "messages": messages,
        "demographics": demographics,
        "explanations": explanations,
        "current_node": "extract_demographics"
    }


def extract_interests(state: FandomAnalysisState) -> FandomAnalysisState:
    """Extract interests information (main topics, favorite eras, popular characters, social media)"""
    print("  [Node] Extracting interests information...")
    
    input_data = state.get("input_data", {})
    main_topic = state.get("main_topic", {})
    web_search_results = state.get("web_search_results", "")
    vectorstore = state.get("vectorstore")
    messages = list(state.get("messages", []))
    
    # Get relevant context
    search_query = "topics themes characters eras story arcs social media platforms"
    interests_context = get_relevant_context(vectorstore, search_query, k=10)
    
    # Use structured output LLM
    structured_llm = llm.with_structured_output(InterestsData)
    
    total_files = input_data.get("total_files", 1)
    
    prompt = f"""Based on the content from {total_files} JSON file(s) about {main_topic.get('name', 'the entertainment asset')}, extract interests information about the fandom.

The content has been loaded from multiple JSON files. Use the relevant context below which contains information from all files.

Web Search Results:
{web_search_results[:1500] if web_search_results else "No additional web information available."}

Relevant context from all files:
{interests_context if interests_context else "No specific context found."}

Extract:
- main_topics: List of main topics or themes this fandom discusses (what they talk about, what interests them) - consider all files
- favorite_eras: List of favorite time periods, eras, or story arcs within the franchise - consider all files
- popular_characters: List of popular characters within this fandom - consider all files
- social_media: List of social media platforms or communities where this fandom is active (e.g., "Reddit", "Twitter", "Discord", "Tumblr") - consider all files

Be specific and detailed based on all available information from all files."""
    
    explanations = state.get("explanations", {})
    
    try:
        result = structured_llm.invoke(prompt)
        interests = result.model_dump()
        
        # Store explanation metadata
        explanations["interests"] = {
            "search_query": search_query,
            "context_used": interests_context[:2000] if interests_context else "No context found",
            "context_length": len(interests_context) if interests_context else 0,
            "web_search_used": bool(web_search_results),
            "web_search_length": len(web_search_results) if web_search_results else 0
        }
        
        response_msg = HumanMessage(content="Extracted interests information")
        messages.append(response_msg)
        
        print("  [OK] Extracted interests information")
        
    except Exception as e:
        print(f"  [Error] Failed to extract interests: {e}")
        import traceback
        traceback.print_exc()
        interests = {
            "main_topics": [],
            "favorite_eras": [],
            "popular_characters": [],
            "social_media": []
        }
        explanations["interests"] = {
            "search_query": search_query,
            "context_used": interests_context[:2000] if interests_context else "No context found",
            "error": str(e)
        }
        try:
            response = llm.invoke(prompt)
            messages.append(response)
        except:
            pass
    
    return {
        **state,
        "messages": messages,
        "interests": interests,
        "explanations": explanations,
        "current_node": "extract_interests"
    }


def generate_fandom_description(state: FandomAnalysisState) -> FandomAnalysisState:
    """Generate the complete fandom description combining all extracted information"""
    print("  [Node] Generating complete fandom description...")
    
    main_topic = state.get("main_topic", {})
    identity = state.get("identity", {})
    demographics = state.get("demographics", {})
    interests = state.get("interests", {})
    messages = list(state.get("messages", []))
    
    # Use structured output LLM
    structured_llm = llm.with_structured_output(FandomData)
    
    prompt = f"""Based on the following extracted information, generate a comprehensive fandom description.

Main Topic:
- Name: {main_topic.get('name', 'Unknown')}
- Franchise: {main_topic.get('franchise', 'Unknown')}
- Description: {main_topic.get('description', 'No description')}

Identity:
{json.dumps(identity, indent=2)}

Demographics:
{json.dumps(demographics, indent=2)}

Interests:
{json.dumps(interests, indent=2)}

Generate a complete fandom description with:
- name: A creative name for this fandom (e.g., "Star Wars Fans", "Marvel Cinematic Universe Enthusiasts")
- franchise: The franchise name (use the one from main topic)
- personality: Overall personality and characteristics of this fandom (3-4 sentences describing their collective traits, behaviors, and community culture)
- created_at: Current timestamp in ISO format
- identity: Use the identity data provided above
- demographics: Use the demographics data provided above
- interests: Use the interests data provided above

Make the personality description rich and detailed, capturing the essence of this fandom community."""
    
    try:
        result = structured_llm.invoke(prompt)
        fandom_data = result.model_dump()
        
        # Set created_at to current timestamp
        fandom_data["created_at"] = datetime.now().isoformat()
        
        response_msg = HumanMessage(content="Generated complete fandom description")
        messages.append(response_msg)
        
        print("  [OK] Generated complete fandom description")
        
    except Exception as e:
        print(f"  [Error] Failed to generate fandom description: {e}")
        import traceback
        traceback.print_exc()
        fandom_data = {
            "name": main_topic.get("name", "Unknown") + " Fandom",
            "franchise": main_topic.get("franchise", "Unknown"),
            "personality": "Fandom personality not available",
            "created_at": datetime.now().isoformat(),
            "identity": identity,
            "demographics": demographics,
            "interests": interests
        }
        try:
            response = llm.invoke(prompt)
            messages.append(response)
        except:
            pass
    
    return {
        **state,
        "messages": messages,
        "fandom_data": fandom_data,
        "current_node": "generate_fandom"
    }


def write_fandom_file(state: FandomAnalysisState) -> FandomAnalysisState:
    """Store fandom_data in state (no file write - will be written in batch at the end)"""
    print("  [Node] Storing fandom description in state...")
    
    fandom_data = state.get("fandom_data", {})
    
    if not fandom_data:
        print("  [Warning] No fandom_data in state")
        return state
    
    print("  [OK] Fandom description stored in state")
    
    return state


# Subgraphs
def create_identity_subgraph():
    """Create a subgraph for identity extraction"""
    identity_graph = StateGraph(FandomAnalysisState)
    identity_graph.add_node("extract_identity", extract_identity)
    identity_graph.set_entry_point("extract_identity")
    identity_graph.add_edge("extract_identity", END)
    return identity_graph.compile()


def create_demographics_subgraph():
    """Create a subgraph for demographics extraction"""
    demographics_graph = StateGraph(FandomAnalysisState)
    demographics_graph.add_node("extract_demographics", extract_demographics)
    demographics_graph.set_entry_point("extract_demographics")
    demographics_graph.add_edge("extract_demographics", END)
    return demographics_graph.compile()


def create_interests_subgraph():
    """Create a subgraph for interests extraction"""
    interests_graph = StateGraph(FandomAnalysisState)
    interests_graph.add_node("extract_interests", extract_interests)
    interests_graph.set_entry_point("extract_interests")
    interests_graph.add_edge("extract_interests", END)
    return interests_graph.compile()


def create_workflow():
    """Create the LangGraph workflow with subgraphs"""
    workflow = StateGraph(FandomAnalysisState)
    
    # Create subgraphs
    identity_subgraph = create_identity_subgraph()
    demographics_subgraph = create_demographics_subgraph()
    interests_subgraph = create_interests_subgraph()
    
    # Add initialization node
    workflow.add_node("initialize", initialize_fandom)
    
    # Add main topic identification
    workflow.add_node("identify_topic", identify_main_topic)
    
    # Add web search
    workflow.add_node("search_web", search_web_info)
    
    # Add subgraphs as nodes
    workflow.add_node("identity", identity_subgraph)
    workflow.add_node("demographics", demographics_subgraph)
    workflow.add_node("interests", interests_subgraph)
    
    # Add final generation and write nodes
    workflow.add_node("generate_fandom", generate_fandom_description)
    workflow.add_node("write_file", write_fandom_file)
    
    # Set entry point
    workflow.set_entry_point("initialize")
    
    # Define flow: initialize -> identify_topic -> search_web -> identity (subgraph) -> demographics (subgraph) -> interests (subgraph) -> generate_fandom -> write_file -> END
    workflow.add_edge("initialize", "identify_topic")
    workflow.add_edge("identify_topic", "search_web")
    workflow.add_edge("search_web", "identity")
    workflow.add_edge("identity", "demographics")
    workflow.add_edge("demographics", "interests")
    workflow.add_edge("interests", "generate_fandom")
    workflow.add_edge("generate_fandom", "write_file")
    workflow.add_edge("write_file", END)
    
    return workflow.compile()


def process_fandom_files(input_dir: Path, output_dir: Path):
    """Read all JSON files and generate a single summary file based on all content"""
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Find all JSON files (recursively)
    input_files = list(input_dir.glob("**/*.json"))
    
    if not input_files:
        print(f"No JSON files found in {input_dir}")
        return
    
    print(f"Found {len(input_files)} file(s) to process")
    for input_file in input_files:
        print(f"  - {input_file.name}")
    print()
    
    print("=" * 60)
    print("Processing all files to generate fandom summary...")
    print("=" * 60 + "\n")
    
    # Create workflow
    workflow = create_workflow()
    
    # Initialize state with all file paths
    # The vectorstore will be created from all files in initialize_fandom
    initial_state: FandomAnalysisState = {
        "input_file_path": "",  # Legacy, not used
        "input_file_paths": input_files,  # List of all file paths
        "input_data": {},  # Will be populated in initialize_fandom
        "main_topic": {},
        "web_search_results": "",
        "messages": [],
        "vectorstore": None,
        "identity": {},
        "demographics": {},
        "interests": {},
        "fandom_data": {},
        "explanations": {},  # Will store explanation metadata for each extraction
        "output_dir": str(output_dir),
        "current_node": ""
    }
    
    # Run workflow once with all files
    try:
        print("  [Workflow] Starting fandom analysis workflow with all files...")
        result = workflow.invoke(initial_state)
        
        # Get fandom data and explanations from result
        fandom_data = result.get('fandom_data', {})
        explanations = result.get('explanations', {})
        
        if fandom_data:
            # Add metadata about source files
            fandom_data['source_files'] = [f.name for f in input_files]
            fandom_data['total_files_processed'] = len(input_files)
            
            # Add explanations to the output
            fandom_data['explanations'] = explanations
            
            # Generate summary file
            print("\n" + "=" * 60)
            print("Generating summary file...")
            print("=" * 60)
            
            output_path = output_dir / "fandom_summary.json"
            
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump(fandom_data, f, indent=2, ensure_ascii=False)
            
            print(f"\n  [OK] Summary file generated: {output_path}")
            print(f"    - Main topic: {result.get('main_topic', {}).get('name', 'Unknown')}")
            print(f"    - Fandom name: {fandom_data.get('name', 'Unknown')}")
            print(f"    - Total files processed: {len(input_files)}")
        else:
            print("\n  [Warning] No fandom data generated")
        
    except Exception as e:
        print(f"\n  [X] Error processing files: {e}")
        import traceback
        traceback.print_exc()
        return
    
    print("\nAll fandom files processed!")


def main():
    """Main entry point"""
    # Print configuration
    print_config_info()
    
    # Get paths
    project_root = Path(__file__).parent.parent
    input_dir = project_root / "assets" / "fandom" / "input"
    output_dir = project_root / "assets" / "fandom" / "output"
    
    print("=" * 60)
    print("Fandom Analysis Agent - LangGraph Workflow")
    print("=" * 60)
    print(f"Input directory: {input_dir}")
    print(f"Output directory: {output_dir}\n")
    
    # Create directories if they don't exist
    input_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Process fandom files
    process_fandom_files(input_dir, output_dir)


if __name__ == "__main__":
    main()

