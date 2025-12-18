"""
Multi-agent system for script analysis.
Identifies scenes in a PDF script and summarizes them based on user-specified ranges.
Shows metadata including page numbers for each scene.
"""
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_core.vectorstores import InMemoryVectorStore
from langchain.tools import tool
from langchain.agents import create_agent
from pydantic import BaseModel, Field
import re
import sys
from typing import List, Dict, Optional, Set


# Global variables for document processing
vector_store: Optional[InMemoryVectorStore] = None
embeddings: Optional[OllamaEmbeddings] = None
all_documents: List = []
raw_documents: List = []  # Store original documents with page metadata


def initialize_document(file_path: str = "./assets/script.pdf"):
    """Initialize the document and create embeddings with page metadata."""
    global vector_store, embeddings, all_documents, raw_documents
    
    # Load PDF document
    loader = PyPDFLoader(file_path)
    raw_documents = loader.load()
    
    # Split documents into chunks while preserving page metadata
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        add_start_index=True
    )
    all_documents = text_splitter.split_documents(raw_documents)
    
    # Create embeddings and vector store
    embeddings = OllamaEmbeddings(model="qwen3-embedding:8b")
    vector_store = InMemoryVectorStore(embeddings)
    vector_store.add_documents(documents=all_documents)
    
    print(f"Document loaded: {len(all_documents)} chunks processed from {len(raw_documents)} pages")
    return vector_store


@tool
def identify_scenes() -> str:
    """
    Identify all scenes in the script document.
    Returns a list of scene numbers with their page numbers and approximate locations.
    """
    if not all_documents:
        return "Document not loaded. Please initialize the document first."
    
    # Search for scene markers in the document
    scene_markers: Dict[int, Dict] = {}  # Use dict to avoid duplicates
    
    # Pattern for explicit scene markers (SCENE 1, Scene 2, scene 3, etc.)
    scene_pattern = re.compile(r'(?:SCENE|Scene|scene)\s*[:\-]?\s*(\d+)', re.IGNORECASE)
    
    # Pattern for INT/EXT scene headers (common in scripts)
    int_ext_pattern = re.compile(r'(?:INT\.|EXT\.|INT|EXT)\s+.*?(?:SCENE|Scene|scene)?\s*[:\-]?\s*(\d+)', re.IGNORECASE)
    
    for i, doc in enumerate(all_documents):
        page_num = doc.metadata.get('page', 'Unknown')
        content = doc.page_content
        
        # Check for explicit scene markers
        matches = scene_pattern.findall(content)
        for match in matches:
            scene_num = int(match)
            if scene_num not in scene_markers:
                preview = content[:300].replace('\n', ' ').strip() + "..."
                scene_markers[scene_num] = {
                    "scene": scene_num,
                    "page": page_num,
                    "chunk_index": i,
                    "preview": preview
                }
        
        # Check for INT/EXT scene headers
        int_ext_matches = int_ext_pattern.findall(content)
        for match in int_ext_matches:
            scene_num = int(match)
            if scene_num not in scene_markers:
                preview = content[:300].replace('\n', ' ').strip() + "..."
                scene_markers[scene_num] = {
                    "scene": scene_num,
                    "page": page_num,
                    "chunk_index": i,
                    "preview": preview
                }
    
    # If no explicit scene markers found, try numbered sections
    if not scene_markers:
        number_pattern = re.compile(r'^\s*(\d+)[\.\)]\s+', re.MULTILINE)
        for i, doc in enumerate(all_documents):
            page_num = doc.metadata.get('page', 'Unknown')
            matches = number_pattern.findall(doc.page_content)
            if matches:
                scene_num = int(matches[0])
                if scene_num not in scene_markers:
                    preview = doc.page_content[:300].replace('\n', ' ').strip() + "..."
                    scene_markers[scene_num] = {
                        "scene": scene_num,
                        "page": page_num,
                        "chunk_index": i,
                        "preview": preview
                    }
    
    if scene_markers:
        result = f"Found {len(scene_markers)} scenes in document:\n\n"
        for scene_num in sorted(scene_markers.keys()):
            marker = scene_markers[scene_num]
            result += f"Scene {marker['scene']} - Page {marker['page']}\n"
            result += f"  Preview: {marker['preview']}\n\n"
        return result
    else:
        return "No explicit scene markers found. The document may need manual scene identification."


@tool
def get_scene_metadata(scene_number: int) -> str:
    """
    Get metadata (including page numbers) for a specific scene.
    Returns page numbers and location information for the scene.
    """
    if not all_documents:
        return "Document not loaded. Please initialize the document first."
    
    # Search for the scene in documents
    scene_pages: Set[int] = set()
    scene_chunks = []
    
    scene_pattern = re.compile(r'(?:SCENE|Scene|scene)\s*[:\-]?\s*' + str(scene_number) + r'\b', re.IGNORECASE)
    
    for i, doc in enumerate(all_documents):
        if scene_pattern.search(doc.page_content):
            page_num = doc.metadata.get('page', 'Unknown')
            if isinstance(page_num, int) or (isinstance(page_num, str) and page_num.isdigit()):
                scene_pages.add(int(page_num) if isinstance(page_num, int) else int(page_num))
            scene_chunks.append({
                "chunk_index": i,
                "page": page_num,
                "content_preview": doc.page_content[:200]
            })
    
    # Also use semantic search as fallback
    if not scene_chunks:
        query = f"scene {scene_number}"
        results = vector_store.similarity_search(query, k=3)
        for doc in results:
            page_num = doc.metadata.get('page', 'Unknown')
            if isinstance(page_num, int) or (isinstance(page_num, str) and page_num.isdigit()):
                scene_pages.add(int(page_num) if isinstance(page_num, int) else int(page_num))
            scene_chunks.append({
                "page": page_num,
                "content_preview": doc.page_content[:200]
            })
    
    if scene_chunks:
        result = f"Metadata for Scene {scene_number}:\n"
        result += f"  Pages: {sorted(scene_pages) if scene_pages else 'Unknown'}\n"
        result += f"  Found in {len(scene_chunks)} chunk(s)\n\n"
        for i, chunk in enumerate(scene_chunks[:3]):  # Show first 3 chunks
            result += f"  Chunk {i+1} (Page {chunk['page']}): {chunk['content_preview']}...\n"
        return result
    else:
        return f"No metadata found for scene {scene_number}"


@tool
def search_scene_content(scene_number: int) -> str:
    """
    Search for content related to a specific scene number.
    Uses semantic search to find relevant chunks and includes page metadata.
    """
    if not vector_store:
        return "Vector store not initialized. Please load the document first."
    
    query = f"scene {scene_number}"
    results = vector_store.similarity_search(query, k=5)
    
    if not results:
        return f"No content found for scene {scene_number}"
    
    content = f"Content related to Scene {scene_number}:\n\n"
    for i, doc in enumerate(results):
        page_num = doc.metadata.get('page', 'Unknown')
        content += f"--- Chunk {i+1} (Page {page_num}) ---\n"
        content += doc.page_content + "\n\n"
    
    return content


@tool
def extract_scene_range(start_scene: int, end_scene: int) -> str:
    """
    Extract content for a range of scenes (from start_scene to end_scene).
    Combines content from multiple scenes and includes page metadata.
    """
    if not vector_store:
        return "Vector store not initialized. Please load the document first."
    
    if start_scene > end_scene:
        return "Error: start_scene must be less than or equal to end_scene"
    
    all_content = []
    scene_metadata = []
    
    for scene_num in range(start_scene, end_scene + 1):
        # Use semantic search to find scene content
        query = f"scene {scene_num}"
        results = vector_store.similarity_search(query, k=3)
        
        if results:
            # Collect page numbers for this scene
            pages = set()
            for doc in results:
                page_num = doc.metadata.get('page', 'Unknown')
                if isinstance(page_num, int) or (isinstance(page_num, str) and page_num.isdigit()):
                    pages.add(int(page_num) if isinstance(page_num, int) else int(page_num))
            
            scene_metadata.append({
                "scene": scene_num,
                "pages": sorted(pages) if pages else ['Unknown']
            })
            
            scene_content = f"\n=== SCENE {scene_num} (Pages: {', '.join(map(str, sorted(pages) if pages else ['Unknown']))}) ===\n"
            for doc in results:
                page_num = doc.metadata.get('page', 'Unknown')
                scene_content += f"[Page {page_num}]\n{doc.page_content}\n\n"
            all_content.append(scene_content)
    
    if not all_content:
        return f"No content found for scenes {start_scene} to {end_scene}"
    
    # Add metadata summary at the beginning
    metadata_summary = "Scene Range Metadata:\n"
    for meta in scene_metadata:
        metadata_summary += f"  Scene {meta['scene']}: Pages {meta['pages']}\n"
    metadata_summary += "\n" + "="*60 + "\n"
    
    return metadata_summary + "\n".join(all_content)


# SCENE IDENTIFIER AGENT
scene_identifier_llm = ChatOllama(model="qwen3:8b", temperature=0)
SCENE_IDENTIFIER_PROMPT = (
    "You are a scene identification specialist for script analysis. "
    "Your role is to identify and locate scenes in script documents. "
    "Use identify_scenes to find all scenes in the document with their page numbers. "
    "Use get_scene_metadata to get detailed metadata including page numbers for specific scenes. "
    "Use search_scene_content to get detailed content for specific scenes. "
    "Always provide clear scene numbers, page numbers, and their locations."
)
scene_identifier_agent = create_agent(
    model=scene_identifier_llm,
    tools=[identify_scenes, get_scene_metadata, search_scene_content],
    system_prompt=SCENE_IDENTIFIER_PROMPT,
)


# SCENE SUMMARIZER AGENT
scene_summarizer_llm = ChatOllama(model="qwen3:8b", temperature=0)
SCENE_SUMMARIZER_PROMPT = (
    "You are a scene summarization specialist for script analysis. "
    "Your role is to analyze and summarize what happens in specific scene ranges. "
    "Use extract_scene_range to get content for a range of scenes (this includes page metadata). "
    "Use search_scene_content to get additional context for specific scenes. "
    "Provide clear, concise summaries of the events, characters, and key plot points. "
    "Include page numbers in your summaries when available. "
    "Focus on what is happening in the scenes, not on technical script details. "
    "Format your summaries with bullet points for clarity. "
    "Always mention the page numbers where scenes occur."
)
scene_summarizer_agent = create_agent(
    model=scene_summarizer_llm,
    tools=[extract_scene_range, search_scene_content, get_scene_metadata],
    system_prompt=SCENE_SUMMARIZER_PROMPT,
)


# CHARACTER ANALYZER AGENT
@tool
def analyze_characters_in_range(start_scene: int, end_scene: int) -> str:
    """
    Extract and analyze characters from a range of scenes.
    Returns the content of scenes with character information for analysis.
    """
    if not vector_store:
        return "Vector store not initialized. Please load the document first."
    
    if start_scene > end_scene:
        return "Error: start_scene must be less than or equal to end_scene"
    
    all_content = []
    scene_metadata = []
    
    for scene_num in range(start_scene, end_scene + 1):
        # Use semantic search to find scene content
        query = f"scene {scene_num} characters dialogue"
        results = vector_store.similarity_search(query, k=4)
        
        if results:
            # Collect page numbers for this scene
            pages = set()
            for doc in results:
                page_num = doc.metadata.get('page', 'Unknown')
                if isinstance(page_num, int) or (isinstance(page_num, str) and page_num.isdigit()):
                    pages.add(int(page_num) if isinstance(page_num, int) else int(page_num))
            
            scene_metadata.append({
                "scene": scene_num,
                "pages": sorted(pages) if pages else ['Unknown']
            })
            
            scene_content = f"\n=== SCENE {scene_num} (Pages: {', '.join(map(str, sorted(pages) if pages else ['Unknown']))}) ===\n"
            for doc in results:
                page_num = doc.metadata.get('page', 'Unknown')
                scene_content += f"[Page {page_num}]\n{doc.page_content}\n\n"
            all_content.append(scene_content)
    
    if not all_content:
        return f"No content found for scenes {start_scene} to {end_scene}"
    
    # Add metadata summary at the beginning
    metadata_summary = f"Character Analysis - Scene Range {start_scene} to {end_scene}:\n"
    for meta in scene_metadata:
        metadata_summary += f"  Scene {meta['scene']}: Pages {meta['pages']}\n"
    metadata_summary += "\n" + "="*60 + "\n"
    
    return metadata_summary + "\n".join(all_content)


character_analyzer_llm = ChatOllama(model="qwen3:8b", temperature=0)
CHARACTER_ANALYZER_PROMPT = (
    "You are a character analysis specialist for script analysis. "
    "Your role is to identify, list, and analyze characters from script scenes. "
    "Use analyze_characters_in_range to get content from a range of scenes. "
    "Use extract_scene_range to get additional scene content if needed. "
    "For each character found, provide:\n"
    "1. Character name (as it appears in the script)\n"
    "2. Physical description (how they look, appearance, age, etc.)\n"
    "3. Personality traits (based on their dialogue, actions, and behavior)\n"
    "4. Role in the scenes (what they do, their function in the story)\n"
    "5. Key quotes or dialogue that reveal their character\n"
    "Format your analysis clearly with character names as headers. "
    "Be specific and cite examples from the script content. "
    "Include page numbers where characters appear. "
    "If a character appears in multiple scenes, provide a comprehensive analysis across all scenes."
)
character_analyzer_agent = create_agent(
    model=character_analyzer_llm,
    tools=[analyze_characters_in_range, extract_scene_range, search_scene_content],
    system_prompt=CHARACTER_ANALYZER_PROMPT,
)


# SUPERVISOR AGENT
@tool
def identify_scenes_task(request: str) -> str:
    """
    Identify scenes in the script document.
    Use this when the user wants to know what scenes exist in the document.
    Returns scene numbers with page metadata.
    """
    result = scene_identifier_agent.invoke({
        "messages": [{"role": "user", "content": request}]
    })
    return result.get("output", result.get("messages", [])[-1].content if result.get("messages") else str(result))


@tool
def summarize_scenes_task(request: str) -> str:
    """
    Summarize scenes in a given range.
    Use this when the user wants a summary of scenes (e.g., 'from scene 1 to 5').
    The request should specify the scene range. Returns summaries with page metadata.
    """
    result = scene_summarizer_agent.invoke({
        "messages": [{"role": "user", "content": request}]
    })
    return result.get("output", result.get("messages", [])[-1].content if result.get("messages") else str(result))


@tool
def analyze_characters_task(request: str) -> str:
    """
    Analyze characters from a range of scenes.
    Use this when the user wants to know about characters, their descriptions, or personalities.
    The request should specify the scene range (e.g., 'characters from scene 1 to 5').
    Returns character analysis including physical descriptions and personality traits.
    """
    result = character_analyzer_agent.invoke({
        "messages": [{"role": "user", "content": request}]
    })
    return result.get("output", result.get("messages", [])[-1].content if result.get("messages") else str(result))


supervisor_llm = ChatOllama(model="qwen3:8b", temperature=0)
SUPERVISOR_PROMPT = (
    "You are a script analysis supervisor coordinating multiple agents. "
    "You can identify scenes, summarize scene ranges, and analyze characters. "
    "All responses should include page number metadata when available. "
    "Break down user requests into appropriate tasks:\n"
    "- Use identify_scenes_task when the user wants to know what scenes exist\n"
    "- Use summarize_scenes_task when the user wants summaries of specific scene ranges\n"
    "- Use analyze_characters_task when the user asks about characters, their descriptions, personalities, or wants to list characters from scenes\n"
    "When a request involves multiple actions, use the tools in sequence. "
    "Always provide clear, helpful responses to the user with page metadata."
)
supervisor_agent = create_agent(
    model=supervisor_llm,
    tools=[identify_scenes_task, summarize_scenes_task, analyze_characters_task],
    system_prompt=SUPERVISOR_PROMPT,
)


def main():
    """Main function to run the multi-agent script analysis system."""
    # Initialize document
    print("Initializing document...")
    try:
        initialize_document()
    except FileNotFoundError:
        print(f"Error: Could not find script.pdf in ./assets/")
        print("Please ensure the PDF file exists or modify the file path.")
        return
    except Exception as e:
        print(f"Error loading document: {str(e)}")
        return
    
    print("\n" + "="*60)
    print("Multi-Agent Script Analysis System")
    print("="*60)
    print("\nAvailable commands:")
    print("- 'identify scenes' - List all scenes with page numbers")
    print("- 'summarize scenes 1 to 5' - Summarize scenes from 1 to 5 (with page numbers)")
    print("- 'analyze characters from scenes 1 to 5' - List and analyze characters with descriptions and personalities")
    print("- 'metadata for scene 3' - Get metadata for a specific scene")
    print("- 'quit' or 'exit' - Exit the system")
    print("\n" + "-"*60 + "\n")
    
    # Interactive loop
    while True:
        try:
            user_input = input("Enter your request (or 'quit' to exit): ").strip()
            
            if user_input.lower() in ['quit', 'exit', 'q']:
                print("Goodbye!")
                break
            
            if not user_input:
                continue
            
            print("\nProcessing request...\n")
            
            result = supervisor_agent.invoke({
                "messages": [{"role": "user", "content": user_input}]
            })
            
            output = result.get("output", result.get("messages", [])[-1].content if result.get("messages") else str(result))
            print("\n" + "="*60)
            print("RESULT:")
            print("="*60)
            print(output)
            print("="*60 + "\n")
            
        except KeyboardInterrupt:
            print("\n\nInterrupted by user. Goodbye!")
            break
        except Exception as e:
            print(f"Error: {str(e)}\n")


if __name__ == "__main__":
    main()
