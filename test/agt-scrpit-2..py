"""
Multi-agent script analysis system.
Extracts and analyzes characters and scenes from PDF scripts with web enrichment.
"""
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings, ChatOllama
from langchain_core.vectorstores import InMemoryVectorStore
from langchain.tools import tool
from langchain.agents import create_agent
from langchain_community.document_loaders import WebBaseLoader
import bs4
import httpx
import re
import sys
import json
from typing import List, Dict, Optional, Set
from urllib.parse import quote
from pydantic import BaseModel, Field


# Global variables for document processing
vector_store: Optional[InMemoryVectorStore] = None
embeddings: Optional[OllamaEmbeddings] = None
all_documents: List = []
raw_documents: List = []


# Pydantic models for structured character information
class CharacterSentiment(BaseModel):
    """Sentiment analysis for a character."""
    primary_emotions: List[str] = Field(default_factory=list, description="Main emotions/feelings expressed by the character")
    emotional_state: str = Field(default="", description="Overall emotional state throughout the script")
    emotional_arc: str = Field(default="", description="How emotions change throughout the script")


class CharacterWebInfo(BaseModel):
    """Web search information for a character."""
    found: bool = Field(default=False, description="Whether web information was found")
    information: str = Field(default="", description="Information found from web search (marked with *web search)")


class Character(BaseModel):
    """Complete character information with all required fields."""
    name: str = Field(description="Character name")
    description: str = Field(description="Description based on the script content")
    sentiments: CharacterSentiment = Field(default_factory=CharacterSentiment, description="Sentiments and emotions of the character")
    role: str = Field(description="Role the character plays in the script (e.g., protagonist, antagonist, supporting, minor)")
    web_info: CharacterWebInfo = Field(default_factory=CharacterWebInfo, description="Information from web search")
    key_dialogue: List[str] = Field(default_factory=list, description="Key dialogue lines from the character")
    page_numbers: List[int] = Field(default_factory=list, description="Page numbers where character appears")
    other_relevant_info: str = Field(default="", description="Any other relevant information about the character")


class CharacterList(BaseModel):
    """List of all characters from the script."""
    characters: List[Character] = Field(description="List of all characters found in the script")


def initialize_document(file_path: str = "./assets/deadpool-and-wolverine-2024.pdf"):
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
def search_script_content(query: str) -> str:
    """Search the script using semantic search. Returns relevant chunks with page numbers."""
    if not vector_store:
        return "Vector store not initialized. Please load the document first."
    
    results = vector_store.similarity_search(query, k=5)
    
    if not results:
        return f"No content found for query: {query}"
    
    content = f"Search results for '{query}':\n\n"
    for i, doc in enumerate(results):
        page_num = doc.metadata.get('page', 'Unknown')
        content += f"--- Result {i+1} (Page {page_num}) ---\n"
        content += doc.page_content + "\n\n"
    
    return content


@tool
def search_web_for_character(character_name: str) -> str:
    """Search web for character information. Use for every character. Continue even if search fails.
    Returns information that should be marked with *web search prefix."""
    try:
        # Use DuckDuckGo HTML search (no API key required)
        search_query = f"{character_name} character analysis personality"
        search_url = f"https://html.duckduckgo.com/html/?q={quote(search_query)}"
        print(f"Searching web for: {character_name}")
        # Try to fetch search results
        with httpx.Client(timeout=10.0) as client:
            response = client.get(search_url, headers={
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
            })
            if response.status_code == 200:
                # Simple extraction of text content
                soup = bs4.BeautifulSoup(response.text, 'html.parser')
                # Extract text from result snippets
                results = soup.find_all(['p', 'div'], class_=lambda x: x and ('result' in x.lower() or 'snippet' in x.lower()))
                if results:
                    content = f"*web search* Information about '{character_name}':\n\n"
                    for i, result in enumerate(results[:3]):  # Limit to first 3 results
                        text = result.get_text(strip=True)
                        if text:
                            content += f"*web search* Source {i+1}: {text[:500]}...\n\n"
                    return content
        
        # Fallback: return a message indicating search was attempted
        return f"*web search* Search attempted for '{character_name}'. Limited information available. Analysis will be based on script content only."
    
    except Exception as e:
        return f"*web search* Search unavailable for '{character_name}': {str(e)}. Analysis will be based on script content only."


@tool
def search_web_for_location(location_name: str) -> str:
    """Search web for location information. Use for every location. Continue even if search fails."""
    try:
        # Use DuckDuckGo HTML search (no API key required)
        search_query = f"{location_name} location place description"
        search_url = f"https://html.duckduckgo.com/html/?q={quote(search_query)}"
        print(search_url)
        print(search_query)
        # Try to fetch search results
        with httpx.Client(timeout=10.0) as client:
            response = client.get(search_url, headers={
                'User-Agent': 'Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36'
            })
            print(response)
            if response.status_code == 200:
                # Simple extraction of text content
                soup = bs4.BeautifulSoup(response.text, 'html.parser')
                # Extract text from result snippets
                results = soup.find_all(['p', 'div'], class_=lambda x: x and ('result' in x.lower() or 'snippet' in x.lower()))
                if results:
                    content = f"Web information about location '{location_name}':\n\n"
                    print(content)
                    for i, result in enumerate(results[:3]):  # Limit to first 3 results
                        text = result.get_text(strip=True)
                        if text:
                            content += f"Source {i+1}: {text[:500]}...\n\n"
                    return content
        
        # Fallback: return a message indicating search was attempted
        return f"Web search attempted for '{location_name}'. Limited information available. Analysis will be based on script content only."
    
    except Exception as e:
        return f"Web search unavailable for '{location_name}': {str(e)}. Analysis will be based on script content only."


# CHARACTER EXTRACTION AGENT
@tool
def extract_all_characters() -> str:
    """Extract all characters from the script. Returns relevant content for character identification."""
    if not vector_store:
        return "Vector store not initialized. Please load the document first."
    
    # Search for character-related content with multiple queries
    queries = [
        "characters names dialogue",
        "character introduction description",
        "character speaking dialogue",
        "character names cast",
        "character says speaks",
        "dialogue character name",
        "character enters appears",
        "character description"
    ]
    
    all_content = []
    seen_pages = set()
    
    for query in queries:
        results = vector_store.similarity_search(query, k=10)  # Increased to get more results
        for doc in results:
            page_num = doc.metadata.get('page', 'Unknown')
            # Avoid duplicates
            page_key = f"{page_num}_{doc.page_content[:100]}"
            if page_key not in seen_pages:
                seen_pages.add(page_key)
                all_content.append({
                    "page": page_num,
                    "content": doc.page_content
                })
    
    # Also search through ALL documents for character name patterns (uppercase names often indicate characters)
    # This helps catch characters that might be missed by semantic search
    character_pattern = re.compile(r'^([A-Z][A-Z\s]+?)(?:\s*:|\s*\(|$)', re.MULTILINE)
    for doc in all_documents:  # Check ALL chunks, not just first 50
        page_num = doc.metadata.get('page', 'Unknown')
        matches = character_pattern.findall(doc.page_content)
        if matches:
            page_key = f"{page_num}_pattern_{doc.page_content[:100]}"
            if page_key not in seen_pages:
                seen_pages.add(page_key)
                all_content.append({
                    "page": page_num,
                    "content": doc.page_content
                })
    
    if not all_content:
        return "No character information found in the script."
    
    content = f"Character-related content from script (found {len(all_content)} relevant chunks):\n\n"
    # Return ALL content, not limited to 20
    for item in all_content:
        content += f"--- Page {item['page']} ---\n"
        content += item['content'] + "\n\n"
    
    return content


character_extractor_llm = ChatOllama(model="qwen3:8b", temperature=0)
CHARACTER_EXTRACTOR_PROMPT = (
    "You are a character analysis expert. Find and list ALL characters from the script (main, supporting, minor).\n\n"
    "For EACH character, you MUST:\n"
    "1. Search the web using search_web_for_character tool (REQUIRED for every character)\n"
    "2. Extract the character's name\n"
    "3. Analyze SENTIMENTS: Identify primary emotions, emotional state, and emotional arc throughout the script\n"
    "   - What emotions does the character express? (joy, sadness, anger, fear, etc.)\n"
    "   - What is their overall emotional state?\n"
    "   - How do their emotions change throughout the script?\n"
    "4. Provide a detailed DESCRIPTION based on the script content (appearance, personality traits, behavior)\n"
    "5. Identify the ROLE in the script (protagonist, antagonist, supporting, minor, narrator, etc.)\n"
    "6. Include WEB SEARCH information (mark all web search data with '*web search*' prefix)\n"
    "7. Extract key dialogue lines that reveal character traits\n"
    "8. Note page numbers where the character appears\n"
    "9. Include any other relevant information (relationships, character development, significance to plot)\n\n"
    "OUTPUT FORMAT:\n"
    "For each character, provide:\n"
    "=== CHARACTER NAME ===\n"
    "Role: [role in script]\n"
    "Description (from script): [detailed description]\n"
    "Sentiments:\n"
    "  - Primary Emotions: [list of emotions]\n"
    "  - Emotional State: [overall state]\n"
    "  - Emotional Arc: [how emotions change]\n"
    "*web search* Information:\n"
    "[web search results marked with *web search* prefix]\n"
    "Key Dialogue:\n"
    "  - \"[dialogue line 1]\"\n"
    "  - \"[dialogue line 2]\"\n"
    "Appears on pages: [page numbers]\n"
    "Other Relevant Information: [additional info]\n\n"
    "IMPORTANT:\n"
    "- ALWAYS call search_web_for_character for EVERY character, even if you think it might fail\n"
    "- Mark ALL web search information with '*web search*' prefix\n"
    "- Analyze sentiments deeply: what emotions does the character express? How do they feel?\n"
    "- Be thorough in descriptions based on script content\n"
    "- Clearly identify the role each character plays\n"
    "- Format your response as a structured list with all the information above for each character\n"
    "- Continue even if web search fails - use script content only in that case\n"
    "- Include page numbers for all character appearances"
)


@tool
def search_characters_by_name(character_name: str) -> str:
    """Search for all occurrences of a character name in the script."""
    if not vector_store:
        return "Vector store not initialized. Please load the document first."
    
    # Search for the character name specifically
    results = vector_store.similarity_search(character_name, k=20)
    
    if not results:
        return f"No content found for character: {character_name}"
    
    content = f"All occurrences of '{character_name}' in the script:\n\n"
    seen_pages = set()
    for doc in results:
        page_num = doc.metadata.get('page', 'Unknown')
        page_key = f"{page_num}_{doc.page_content[:50]}"
        if page_key not in seen_pages:
            seen_pages.add(page_key)
            content += f"--- Page {page_num} ---\n"
            content += doc.page_content + "\n\n"
    
    return content

character_extractor_agent = create_agent(
    model=character_extractor_llm,
    tools=[extract_all_characters, search_script_content, search_web_for_character, search_characters_by_name],
    system_prompt=CHARACTER_EXTRACTOR_PROMPT,
)


# SCENE/PLACE EXTRACTION AGENT
@tool
def extract_all_scenes_and_places() -> str:
    """Extract all scenes and places from the script. Returns relevant content for scene identification."""
    if not vector_store:
        return "Vector store not initialized. Please load the document first."
    
    # Search for scene and location-related content
    queries = [
        "scene location place setting",
        "INT EXT interior exterior",
        "location description setting",
        "scene header location"
    ]
    
    all_content = []
    seen_pages = set()
    
    for query in queries:
        results = vector_store.similarity_search(query, k=3)
        for doc in results:
            page_num = doc.metadata.get('page', 'Unknown')
            # Avoid duplicates
            page_key = f"{page_num}_{doc.page_content[:100]}"
            if page_key not in seen_pages:
                seen_pages.add(page_key)
                all_content.append({
                    "page": page_num,
                    "content": doc.page_content
                })
    
    # Also search for explicit scene markers
    scene_pattern = re.compile(r'(?:SCENE|Scene|scene|INT\.|EXT\.|INT|EXT)\s+.*?', re.IGNORECASE)
    for doc in all_documents:
        if scene_pattern.search(doc.page_content):
            page_num = doc.metadata.get('page', 'Unknown')
            page_key = f"{page_num}_{doc.page_content[:100]}"
            if page_key not in seen_pages:
                seen_pages.add(page_key)
                all_content.append({
                    "page": page_num,
                    "content": doc.page_content
                })
    
    if not all_content:
        return "No scene or location information found in the script."
    
    content = "Scene and location-related content from script:\n\n"
    for item in all_content[:15]:  # Limit to first 15 unique chunks
        content += f"--- Page {item['page']} ---\n"
        content += item['content'] + "\n\n"
    
    return content


scene_extractor_llm = ChatOllama(model="qwen3:8b", temperature=0)
SCENE_EXTRACTOR_PROMPT = (
    "Find ALL scenes and places in the script. "
    "For each: search web, then provide name, type (INT/EXT), description, what happens, and characters present. "
    "Include page numbers. List all even if web search fails."
)
scene_extractor_agent = create_agent(
    model=scene_extractor_llm,
    tools=[extract_all_scenes_and_places, search_script_content, search_web_for_location],
    system_prompt=SCENE_EXTRACTOR_PROMPT,
)


# SUPERVISOR AGENT
def format_character_output(characters_data: str) -> str:
    """Format character output using Pydantic models for better structure.
    Tries to parse JSON if available, otherwise returns well-formatted text."""
    try:
        # Try to extract JSON from the output if it exists
        json_match = re.search(r'\{.*\}', characters_data, re.DOTALL)
        if json_match:
            try:
                json_data = json.loads(json_match.group())
                # If it's a list of characters or has characters key
                if isinstance(json_data, list):
                    characters_list = json_data
                elif isinstance(json_data, dict) and 'characters' in json_data:
                    characters_list = json_data['characters']
                else:
                    characters_list = [json_data]
                
                # Try to create Pydantic models
                formatted_output = "="*60 + "\n"
                formatted_output += "CHARACTER ANALYSIS (Structured)\n"
                formatted_output += "="*60 + "\n\n"
                
                for i, char_data in enumerate(characters_list, 1):
                    try:
                        char = Character(**char_data) if isinstance(char_data, dict) else None
                        if char:
                            formatted_output += f"\n{'='*60}\n"
                            formatted_output += f"CHARACTER {i}: {char.name}\n"
                            formatted_output += f"{'='*60}\n"
                            formatted_output += f"Role: {char.role}\n"
                            formatted_output += f"\nDescription (from script):\n{char.description}\n"
                            formatted_output += f"\nSentiments:\n"
                            formatted_output += f"  - Primary Emotions: {', '.join(char.sentiments.primary_emotions) if char.sentiments.primary_emotions else 'N/A'}\n"
                            formatted_output += f"  - Emotional State: {char.sentiments.emotional_state or 'N/A'}\n"
                            formatted_output += f"  - Emotional Arc: {char.sentiments.emotional_arc or 'N/A'}\n"
                            if char.web_info.found:
                                formatted_output += f"\n*web search* Information:\n{char.web_info.information}\n"
                            if char.key_dialogue:
                                formatted_output += f"\nKey Dialogue:\n"
                                for dialogue in char.key_dialogue:
                                    formatted_output += f"  - \"{dialogue}\"\n"
                            if char.page_numbers:
                                formatted_output += f"\nAppears on pages: {', '.join(map(str, char.page_numbers))}\n"
                            if char.other_relevant_info:
                                formatted_output += f"\nOther Relevant Information:\n{char.other_relevant_info}\n"
                    except Exception as e:
                        # If Pydantic parsing fails, format as dict
                        formatted_output += f"\n{'='*60}\n"
                        formatted_output += f"CHARACTER {i}\n"
                        formatted_output += f"{'='*60}\n"
                        formatted_output += json.dumps(char_data, indent=2, ensure_ascii=False) + "\n"
                
                return formatted_output
            except json.JSONDecodeError:
                pass
        
        # If no JSON found or parsing failed, return original with clear formatting
        return characters_data
    except Exception as e:
        return f"Error formatting output: {str(e)}\n\nRaw output:\n{characters_data}"


@tool
def analyze_characters_task(request: str) -> str:
    """Analyze all characters from the script. Includes web enrichment when available.
    Returns structured information with sentiments, description, role, web search data, and other relevant info."""
    result = character_extractor_agent.invoke({
        "messages": [{"role": "user", "content": request}]
    })
    # Extract the output from the result
    output = ""
    if isinstance(result, dict):
        if "output" in result:
            output = result["output"]
        elif "messages" in result and result["messages"]:
            last_message = result["messages"][-1]
            if hasattr(last_message, 'content'):
                output = last_message.content
            else:
                output = str(last_message)
    else:
        output = str(result)
    
    # Format the output with clear structure
    return format_character_output(output)


@tool
def analyze_scenes_task(request: str) -> str:
    """Analyze all scenes and places from the script. Includes web enrichment when available."""
    result = scene_extractor_agent.invoke({
        "messages": [{"role": "user", "content": request}]
    })
    # Extract the output from the result
    if isinstance(result, dict):
        if "output" in result:
            return result["output"]
        elif "messages" in result and result["messages"]:
            last_message = result["messages"][-1]
            if hasattr(last_message, 'content'):
                return last_message.content
            return str(last_message)
    return str(result)


supervisor_llm = ChatOllama(model="qwen3:8b", temperature=0)
SUPERVISOR_PROMPT = (
    "Route requests: analyze_characters_task for characters, analyze_scenes_task for scenes, "
    "or both if needed. Provide clear, complete responses."
)
supervisor_agent = create_agent(
    model=supervisor_llm,
    tools=[analyze_characters_task, analyze_scenes_task],
    system_prompt=SUPERVISOR_PROMPT,
)


def main():
    """Main function to run the multi-agent script analysis system."""
    # Get file path from command line or use default
    file_path = "./assets/the-simpsons-924-lost-our-lisa-1998.pdf"
    if len(sys.argv) > 1:
        file_path = sys.argv[1]
    
    # Initialize document
    print("Initializing document...")
    try:
        initialize_document(file_path)
    except FileNotFoundError:
        print(f"Error: Could not find {file_path}")
        print("Usage: python agt-script.py [path_to_script.pdf]")
        print("Default: ./assets/script.pdf")
        return
    except Exception as e:
        print(f"Error loading document: {str(e)}")
        return
    
    print("\n" + "="*60)
    print("Multi-Agent Script Analysis System")
    print("="*60)
    print("\nThis system can:")
    print("  - List and analyze ALL characters with:")
    print("    * Sentiments and emotional analysis")
    print("    * Description based on script")
    print("    * Role in the script")
    print("    * Web search information (marked with *web search*)")
    print("    * Key dialogue and page numbers")
    print("    * Other relevant information")
    print("  - List and analyze ALL scenes/places with detailed information")
    print("  - Enrich information with web search when available")
    print("\nAvailable commands:")
    print("  - 'list all characters' or 'analyze characters'")
    print("  - 'list all scenes' or 'analyze scenes'")
    print("  - 'analyze characters and scenes'")
    print("  - 'quit' or 'exit' - Exit the system")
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
            
            # Extract output
            if isinstance(result, dict):
                if "output" in result:
                    output = result["output"]
                elif "messages" in result and result["messages"]:
                    last_message = result["messages"][-1]
                    if hasattr(last_message, 'content'):
                        output = last_message.content
                    else:
                        output = str(last_message)
                else:
                    output = str(result)
            else:
                output = str(result)
            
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
            import traceback
            traceback.print_exc()


if __name__ == "__main__":
    main()

