"""
Text Analysis Agent - LangGraph Workflow
Analyzes markdown text files to extract comprehensive information including content, style, purpose, and context.
"""

import json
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
from pydantic import BaseModel, Field

# Add parent directory to path to import config
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import get_llm, get_embeddings, print_config_info

# Load environment variables
load_dotenv()

# Initialize LLM and embeddings using configuration
llm = get_llm(temperature=0.7)
embeddings = get_embeddings()


# Pydantic models for structured output
class ContentAnalysis(BaseModel):
    """Content analysis - what does it say?"""
    topic: str = Field(description="Main topic or subject of the text")
    principal_idea: str = Field(description="The principal or main idea of the text (2-3 sentences)")
    secondary_ideas: List[str] = Field(description="List of secondary ideas or supporting points (3-5 ideas)")
    summary: str = Field(description="Comprehensive summary of the text content (4-5 sentences)")
    key_concepts: List[str] = Field(description="List of key concepts, terms, or important elements (5-7 concepts)")
    arguments: List[str] = Field(description="List of main arguments or claims made in the text (3-5 arguments)")
    suppositions: List[str] = Field(description="List of assumptions or suppositions underlying the text (2-4 suppositions)")
    conclusions: List[str] = Field(description="List of conclusions or final points made in the text (2-4 conclusions)")


class StyleAnalysis(BaseModel):
    """Style analysis - how does it say?"""
    tone: str = Field(description="Overall tone of the text (e.g., 'formal', 'informal', 'academic', 'conversational', 'persuasive', 'neutral')")
    formality: str = Field(description="Level of formality (e.g., 'very formal', 'formal', 'neutral', 'informal', 'very informal')")
    feeling: str = Field(description="Emotional feeling or atmosphere conveyed by the text (2-3 sentences)")
    sentiments: List[str] = Field(description="List of sentiments or emotional tones present in the text (e.g., 'optimistic', 'critical', 'nostalgic', 'concerned')")


class PurposeAnalysis(BaseModel):
    """Purpose analysis - Why is he saying this, and from what perspective?"""
    purpose: str = Field(description="The purpose or objective of the text - why was it written? (2-3 sentences)")
    intention: str = Field(description="The author's intention or goal in writing this text (2-3 sentences)")
    ideology: str = Field(description="Ideological perspective, worldview, or philosophical stance evident in the text (2-3 sentences)")
    context: str = Field(description="Contextual information about when, where, or under what circumstances this text was created or should be understood (3-4 sentences)")
    experience: str = Field(description="The experience, perspective, or background that informs this text (2-3 sentences)")
    resources: List[str] = Field(description="List of resources, references, or sources mentioned or implied in the text (if any)")


class OpinionAnalysis(BaseModel):
    """Opinion analysis"""
    opinion: str = Field(description="Critical opinion or analysis of the text, its quality, effectiveness, and significance (3-4 sentences)")


class TextAnalysisState(TypedDict):
    """State for the text analysis workflow"""
    text_content: str
    file_name: str
    messages: Annotated[Sequence[BaseMessage], add_messages]
    vectorstore: Optional[InMemoryVectorStore]
    content_analysis: Dict[str, Any]
    style_analysis: Dict[str, Any]
    purpose_analysis: Dict[str, Any]
    opinion: str
    current_node: str


def read_text_file(file_path: Path) -> str:
    """Read text content from a markdown file"""
    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            return f.read()
    except Exception as e:
        raise Exception(f"Error reading text file {file_path}: {e}")


def create_vectorstore_from_text(text_content: str) -> InMemoryVectorStore:
    """Create a vectorstore from text content using embeddings"""
    print("  [Node] Creating embeddings and vectorstore...")
    
    # Split text into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len,
    )
    chunks = text_splitter.split_text(text_content)
    
    # Create vectorstore
    vectorstore = InMemoryVectorStore.from_texts(chunks, embeddings)
    
    print(f"  ✓ Created vectorstore with {len(chunks)} chunks")
    return vectorstore


def get_relevant_context(vectorstore: Optional[InMemoryVectorStore], query: str, k: int = 10) -> str:
    """Retrieve relevant context from vectorstore for a query"""
    if vectorstore is None:
        return ""
    
    try:
        docs = vectorstore.similarity_search(query, k=k)
        context = "\n\n".join([doc.page_content for doc in docs])
        return context
    except Exception as e:
        print(f"  [Warning] Failed to retrieve context: {e}")
        return ""


def create_analysis_prompt(text_content: str, analysis_type: str, context: str = "") -> str:
    """Create a prompt for text analysis"""
    if context:
        base_prompt = f"""Analyze the following text. Use the provided context to understand the full document:

CONTEXT (relevant sections from the document):
{context}

FULL TEXT:
{text_content}

"""
    else:
        base_prompt = f"""Analyze the following text:

{text_content}

"""
    
    if analysis_type == "content":
        return base_prompt + """Analyze WHAT the text says. Extract:
- topic: Main topic or subject
- principal_idea: The main idea (2-3 sentences)
- secondary_ideas: List of 3-5 secondary or supporting ideas
- summary: Comprehensive summary (4-5 sentences)
- key_concepts: List of 5-7 key concepts or important terms
- arguments: List of 3-5 main arguments or claims
- suppositions: List of 2-4 assumptions underlying the text
- conclusions: List of 2-4 conclusions or final points"""
    
    elif analysis_type == "style":
        return base_prompt + """Analyze HOW the text says it. Extract:
- tone: Overall tone (e.g., 'formal', 'informal', 'academic', 'conversational', 'persuasive', 'neutral')
- formality: Level of formality (e.g., 'very formal', 'formal', 'neutral', 'informal', 'very informal')
- feeling: Emotional feeling or atmosphere (2-3 sentences)
- sentiments: List of sentiments or emotional tones present (e.g., 'optimistic', 'critical', 'nostalgic', 'concerned')"""
    
    elif analysis_type == "purpose":
        return base_prompt + """Analyze Why is he saying this, and from what perspective. Extract:
- purpose: The purpose or objective - why was it written? (2-3 sentences)
- intention: The author's intention or goal (2-3 sentences)
- ideology: Ideological perspective, worldview, or philosophical stance (2-3 sentences)
- context: Contextual information about when, where, or circumstances (3-4 sentences)
- experience: The experience, perspective, or background that informs this text (2-3 sentences)
- resources: List of resources, references, or sources mentioned or implied (if any)"""
    
    elif analysis_type == "opinion":
        return base_prompt + """Provide a critical opinion or analysis of the text, its quality, effectiveness, and significance (3-4 sentences)."""
    
    return base_prompt


def analyze_content(state: TextAnalysisState) -> TextAnalysisState:
    """Analyze content - what does it say?"""
    print("  [Node] Analyzing content (what does it say?)...")
    
    text_content = state.get("text_content", "")
    vectorstore = state.get("vectorstore")
    
    if not text_content:
        print("  [Error] No text content in state")
        return state
    
    # Get relevant context using embeddings
    query = "main topic principal idea key concepts arguments conclusions"
    context = get_relevant_context(vectorstore, query, k=10)
    
    prompt = create_analysis_prompt(text_content, "content", context)
    
    try:
        structured_llm = llm.with_structured_output(ContentAnalysis)
        result = structured_llm.invoke(prompt)
        
        # Convert Pydantic model to dict for state storage
        content_dict = result.model_dump()
        
    except Exception as e:
        print(f"  [Error] Failed to analyze content: {e}")
        import traceback
        traceback.print_exc()
        content_dict = {
            "topic": "",
            "principal_idea": "",
            "secondary_ideas": [],
            "summary": "",
            "key_concepts": [],
            "arguments": [],
            "suppositions": [],
            "conclusions": []
        }
    
    return {
        **state,
        "content_analysis": content_dict,
        "current_node": "content"
    }


def analyze_style(state: TextAnalysisState) -> TextAnalysisState:
    """Analyze style - how does it say?"""
    print("  [Node] Analyzing style (how does it say?)...")
    
    text_content = state.get("text_content", "")
    vectorstore = state.get("vectorstore")
    
    if not text_content:
        print("  [Error] No text content in state")
        return state
    
    # Get relevant context using embeddings
    query = "tone formality feeling sentiments emotional atmosphere"
    context = get_relevant_context(vectorstore, query, k=10)
    
    prompt = create_analysis_prompt(text_content, "style", context)
    
    try:
        structured_llm = llm.with_structured_output(StyleAnalysis)
        result = structured_llm.invoke(prompt)
        
        # Convert Pydantic model to dict for state storage
        style_dict = result.model_dump()
        
    except Exception as e:
        print(f"  [Error] Failed to analyze style: {e}")
        import traceback
        traceback.print_exc()
        style_dict = {
            "tone": "",
            "formality": "",
            "feeling": "",
            "sentiments": []
        }
    
    return {
        **state,
        "style_analysis": style_dict,
        "current_node": "style"
    }


def analyze_purpose(state: TextAnalysisState) -> TextAnalysisState:
    """Analyze purpose - Why is he saying this, and from what perspective?"""
    print("  [Node] Analyzing purpose (Why is he saying this, and from what perspective?)...")
    
    text_content = state.get("text_content", "")
    vectorstore = state.get("vectorstore")
    
    if not text_content:
        print("  [Error] No text content in state")
        return state
    
    # Get relevant context using embeddings
    query = "purpose intention ideology context experience resources background"
    context = get_relevant_context(vectorstore, query, k=10)
    
    prompt = create_analysis_prompt(text_content, "purpose", context)
    
    try:
        structured_llm = llm.with_structured_output(PurposeAnalysis)
        result = structured_llm.invoke(prompt)
        
        # Convert Pydantic model to dict for state storage
        purpose_dict = result.model_dump()
        
    except Exception as e:
        print(f"  [Error] Failed to analyze purpose: {e}")
        import traceback
        traceback.print_exc()
        purpose_dict = {
            "purpose": "",
            "intention": "",
            "ideology": "",
            "context": "",
            "experience": "",
            "resources": []
        }
    
    return {
        **state,
        "purpose_analysis": purpose_dict,
        "current_node": "purpose"
    }


def generate_opinion(state: TextAnalysisState) -> TextAnalysisState:
    """Generate opinion analysis"""
    print("  [Node] Generating opinion...")
    
    text_content = state.get("text_content", "")
    vectorstore = state.get("vectorstore")
    content_analysis = state.get("content_analysis", {})
    style_analysis = state.get("style_analysis", {})
    purpose_analysis = state.get("purpose_analysis", {})
    
    if not text_content:
        print("  [Error] No text content in state")
        return state
    
    # Get relevant context using embeddings
    query = "critical analysis quality effectiveness significance overall assessment"
    context = get_relevant_context(vectorstore, query, k=10)
    
    # Create a comprehensive prompt that includes previous analyses
    context_section = f"\nCONTEXT (relevant sections):\n{context}\n" if context else ""
    prompt = f"""Based on the following text and its analysis, provide a critical opinion:{context_section}

TEXT:
{text_content}

CONTENT ANALYSIS:
- Topic: {content_analysis.get('topic', 'N/A')}
- Principal Idea: {content_analysis.get('principal_idea', 'N/A')}
- Key Concepts: {', '.join(content_analysis.get('key_concepts', []))}

STYLE ANALYSIS:
- Tone: {style_analysis.get('tone', 'N/A')}
- Formality: {style_analysis.get('formality', 'N/A')}

PURPOSE ANALYSIS:
- Purpose: {purpose_analysis.get('purpose', 'N/A')}
- Intention: {purpose_analysis.get('intention', 'N/A')}

Provide a critical opinion or analysis of the text, its quality, effectiveness, and significance (3-4 sentences)."""
    
    try:
        structured_llm = llm.with_structured_output(OpinionAnalysis)
        result = structured_llm.invoke(prompt)
        opinion = result.opinion
        
    except Exception as e:
        print(f"  [Error] Failed to generate opinion: {e}")
        import traceback
        traceback.print_exc()
        opinion = "Opinion not available"
    
    return {
        **state,
        "opinion": opinion,
        "current_node": "opinion"
    }


def create_vectorstore_node(state: TextAnalysisState) -> TextAnalysisState:
    """Create vectorstore from text content"""
    print("  [Node] Creating vectorstore from text...")
    
    text_content = state.get("text_content", "")
    if not text_content:
        print("  [Error] No text content in state")
        return state
    
    vectorstore = create_vectorstore_from_text(text_content)
    
    return {
        **state,
        "vectorstore": vectorstore,
        "current_node": "vectorstore"
    }


def create_content_subgraph():
    """Create a subgraph for content analysis"""
    content_graph = StateGraph(TextAnalysisState)
    content_graph.add_node("analyze_content", analyze_content)
    content_graph.set_entry_point("analyze_content")
    content_graph.add_edge("analyze_content", END)
    return content_graph.compile()


def create_style_subgraph():
    """Create a subgraph for style analysis"""
    style_graph = StateGraph(TextAnalysisState)
    style_graph.add_node("analyze_style", analyze_style)
    style_graph.set_entry_point("analyze_style")
    style_graph.add_edge("analyze_style", END)
    return style_graph.compile()


def create_purpose_subgraph():
    """Create a subgraph for purpose analysis"""
    purpose_graph = StateGraph(TextAnalysisState)
    purpose_graph.add_node("analyze_purpose", analyze_purpose)
    purpose_graph.set_entry_point("analyze_purpose")
    purpose_graph.add_edge("analyze_purpose", END)
    return purpose_graph.compile()


def write_output_file(state: TextAnalysisState) -> TextAnalysisState:
    """Read all analysis from state, convert to JSON and write to file"""
    print("  [Node] Writing analysis to file...")
    
    content_analysis = state.get("content_analysis", {})
    style_analysis = state.get("style_analysis", {})
    purpose_analysis = state.get("purpose_analysis", {})
    opinion = state.get("opinion", "")
    file_name = state.get("file_name", "unknown")
    
    # Get project root
    project_root = Path(__file__).parent.parent
    output_dir = project_root / "assets" / "text" / "output"
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Create output JSON structure as specified in PRD
    output_data = {
        "topic": content_analysis.get("topic", ""),
        "purpose": purpose_analysis.get("purpose", ""),
        "principal_idea": content_analysis.get("principal_idea", ""),
        "secondary_ideas": content_analysis.get("secondary_ideas", []),
        "summary": content_analysis.get("summary", ""),
        "key_concepts": content_analysis.get("key_concepts", []),
        "context": purpose_analysis.get("context", ""),
        "experience": purpose_analysis.get("experience", ""),
        "opinion": opinion,
        "conclusion": ", ".join(content_analysis.get("conclusions", [])) if content_analysis.get("conclusions") else "",
        "tone": style_analysis.get("tone", ""),
        "formality": style_analysis.get("formality", ""),
        "resources": purpose_analysis.get("resources", []),
        "ideology": purpose_analysis.get("ideology", ""),
        "intention": purpose_analysis.get("intention", ""),
        "sentiments": style_analysis.get("sentiments", []),
        "feeling": style_analysis.get("feeling", "")
    }
    
    # Write to analysis.json
    output_path = output_dir / "analysis.json"
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)
    
    print(f"  ✓ Written analysis to {output_path}")
    
    return state


def create_workflow():
    """Create the LangGraph workflow with subgraphs"""
    workflow = StateGraph(TextAnalysisState)
    
    # Create subgraphs
    content_subgraph = create_content_subgraph()
    style_subgraph = create_style_subgraph()
    purpose_subgraph = create_purpose_subgraph()
    
    # Add vectorstore creation node (must be first)
    workflow.add_node("vectorstore", create_vectorstore_node)
    
    # Add subgraphs as nodes
    workflow.add_node("content", content_subgraph)
    workflow.add_node("style", style_subgraph)
    workflow.add_node("purpose", purpose_subgraph)
    
    # Add processing nodes
    workflow.add_node("opinion", generate_opinion)
    workflow.add_node("write_output", write_output_file)
    
    # Set entry point
    workflow.set_entry_point("vectorstore")
    
    # Define flow: vectorstore -> content -> style -> purpose -> opinion -> write_output -> END
    workflow.add_edge("vectorstore", "content")
    workflow.add_edge("content", "style")
    workflow.add_edge("style", "purpose")
    workflow.add_edge("purpose", "opinion")
    workflow.add_edge("opinion", "write_output")
    workflow.add_edge("write_output", END)
    
    return workflow.compile()


def process_text_files(input_dir: Path, output_dir: Path):
    """Process all markdown text files in the input directory"""
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Find all markdown files
    text_files = list(input_dir.glob("*.md"))
    
    if not text_files:
        print(f"No markdown files found in {input_dir}")
        return
    
    print(f"Found {len(text_files)} text file(s) to process\n")
    
    # Create workflow
    workflow = create_workflow()
    
    # Process each text file
    for i, text_file in enumerate(text_files, 1):
        print(f"[{i}/{len(text_files)}] Processing: {text_file.name}")
        
        try:
            # Read text content
            print("  [Step] Reading text file...")
            text_content = read_text_file(text_file)
            
            if not text_content.strip():
                print(f"  ✗ Error: File {text_file.name} is empty")
                continue
            
            print(f"  ✓ Read {len(text_content)} characters from file")
            
            # Initialize state
            initial_state: TextAnalysisState = {
                "text_content": text_content,
                "file_name": text_file.stem,
                "messages": [],
                "vectorstore": None,
                "content_analysis": {},
                "style_analysis": {},
                "purpose_analysis": {},
                "opinion": "",
                "current_node": ""
            }
            
            # Run workflow
            print("\n  [Workflow] Starting analysis workflow...")
            result = workflow.invoke(initial_state)
            
            print(f"\n  ✓ Analysis complete:")
            print(f"    - Topic: {result.get('content_analysis', {}).get('topic', 'N/A')}")
            print(f"    - Tone: {result.get('style_analysis', {}).get('tone', 'N/A')}")
            print(f"    - Output written to: {output_dir / 'analysis.json'}\n")
            
        except Exception as e:
            print(f"  ✗ Error processing {text_file.name}: {e}\n")
            import traceback
            traceback.print_exc()
            continue
    
    print("All text files processed!")


def main():
    """Main entry point"""
    # Print configuration
    print_config_info()
    
    # Get paths
    project_root = Path(__file__).parent.parent
    input_dir = project_root / "assets" / "text" / "input"
    output_dir = project_root / "assets" / "text" / "output"
    
    print("=" * 60)
    print("Text Analysis Agent - LangGraph Workflow")
    print("=" * 60)
    print(f"Input directory: {input_dir}")
    print(f"Output directory: {output_dir}\n")
    
    # Process text files
    process_text_files(input_dir, output_dir)


if __name__ == "__main__":
    main()

