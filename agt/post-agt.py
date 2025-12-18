"""
Post Analysis Agent - LangGraph Workflow
Analyzes Reddit posts and comments to extract sentiment, personality, summary, opinion, and web search information.
"""

import json
import os
from pathlib import Path
from typing import TypedDict, Annotated, Sequence
from operator import add

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_tavily import TavilySearch
from langchain_ollama import ChatOllama
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from dotenv import load_dotenv

# Try to import Tavily client directly as fallback
try:
    from tavily import TavilyClient
    TAVILY_CLIENT_AVAILABLE = True
except ImportError:
    TAVILY_CLIENT_AVAILABLE = False
 
# Load environment variables
load_dotenv()

# Initialize LLM
llm = ChatOllama(model="qwen3:8b", temperature=0.7)

# Initialize web search tool (optional if API key is available)
tavily_tool = None
tavily_client = None
tavily_api_key = os.getenv("TAVILY_API_KEY")
if tavily_api_key:
    try:
        tavily_tool = TavilySearch(max_results=3, api_key=tavily_api_key)
    except Exception as e:
        print(f"Warning: Could not initialize TavilySearch tool: {e}")
        tavily_tool = None
    
    # Also try to initialize Tavily client directly as fallback
    if TAVILY_CLIENT_AVAILABLE:
        try:
            tavily_client = TavilyClient(api_key=tavily_api_key)
        except Exception as e:
            print(f"Warning: Could not initialize Tavily client: {e}")
            tavily_client = None
else:
    print("Warning: TAVILY_API_KEY not found. Web search will be disabled.")


class AnalysisState(TypedDict):
    """State for the analysis workflow"""
    post_data: dict
    messages: Annotated[Sequence[BaseMessage], add_messages]
    summary: str
    sentiment: str
    personality: str
    opinion: str
    web_search: list
    core_ideas: list
    current_node: str


def create_analysis_prompt(post_data: dict) -> str:
    """Create a comprehensive prompt from post data"""
    title = post_data.get("title", "")
    content = post_data.get("content", "")
    author = post_data.get("author", "")
    subreddit = post_data.get("subreddit", "")
    comments = post_data.get("comments", [])
    
    # Format comments
    comments_text = "\n".join([
        f"  - {c.get('author', 'Unknown')}: {c.get('content', '')[:200]}"
        for c in comments[:10]  # Limit to first 10 comments
    ])
    
    prompt = f"""Analyze the following Reddit post:

Title: {title}
Author: {author}
Subreddit: r/{subreddit}
Content: {content}

Top Comments:
{comments_text}

Please provide a detailed analysis."""
    
    return prompt


def analyze_sentiment(state: AnalysisState) -> AnalysisState:
    """Analyze sentiment of the post and comments"""
    print("  [Node] Analyzing sentiment...")
    
    prompt = create_analysis_prompt(state["post_data"])
    system_prompt = """You are an expert sentiment analyst. Analyze the overall sentiment of the Reddit post and its comments. 
    Consider both the post content and the comments. Provide a single word or short phrase describing the sentiment (e.g., "positive", "negative", "neutral", "mixed", "controversial")."""
    
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=prompt + "\n\nWhat is the overall sentiment?")
    ]
    
    response = llm.invoke(messages)
    sentiment = response.content.strip()
    
    return {
        **state,
        "sentiment": sentiment,
        "current_node": "sentiment"
    }


def analyze_personality(state: AnalysisState) -> AnalysisState:
    """Analyze personality traits from the post and comments"""
    print("  [Node] Analyzing personality...")
    
    prompt = create_analysis_prompt(state["post_data"])
    system_prompt = """You are a personality analyst. Based on the writing style, tone, and content of the post and comments, 
    identify key personality traits or characteristics. Provide a brief description (2-3 sentences) of the personality profile."""
    
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=prompt + "\n\nWhat personality traits can be identified?")
    ]
    
    response = llm.invoke(messages)
    personality = response.content.strip()
    
    return {
        **state,
        "personality": personality,
        "current_node": "personality"
    }


def generate_summary(state: AnalysisState) -> AnalysisState:
    """Generate a general summary of the post"""
    print("  [Node] Generating summary...")
    
    prompt = create_analysis_prompt(state["post_data"])
    system_prompt = """You are a content summarizer. Create a concise but comprehensive summary of the Reddit post, 
    including the main topic, key points, and important context from comments. Keep it to 3-4 sentences."""
    
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=prompt + "\n\nProvide a summary of this post.")
    ]
    
    response = llm.invoke(messages)
    summary = response.content.strip()
    
    return {
        **state,
        "summary": summary,
        "current_node": "summary"
    }


def extract_core_ideas(state: AnalysisState) -> AnalysisState:
    """Extract core ideas from the post"""
    print("  [Node] Extracting core ideas...")
    
    prompt = create_analysis_prompt(state["post_data"])
    system_prompt = """You are an idea extractor. Identify the main core ideas or themes from this Reddit post and its comments. 
    Return a JSON array of strings, each representing a core idea (3-5 ideas total)."""
    
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=prompt + "\n\nExtract the core ideas as a JSON array of strings.")
    ]
    
    response = llm.invoke(messages)
    ideas_text = response.content.strip()
    
    # Try to parse JSON from response
    try:
        # Extract JSON array if wrapped in markdown code blocks
        if "```" in ideas_text:
            json_start = ideas_text.find("[")
            json_end = ideas_text.rfind("]") + 1
            ideas_text = ideas_text[json_start:json_end]
        core_ideas = json.loads(ideas_text)
        if not isinstance(core_ideas, list):
            core_ideas = [str(core_ideas)]
    except Exception:
        # Fallback: split by lines or commas
        core_ideas = [line.strip() for line in ideas_text.replace("[", "").replace("]", "").split(",") if line.strip()]
        if not core_ideas:
            core_ideas = [ideas_text]
    
    return {
        **state,
        "core_ideas": core_ideas,
        "current_node": "core_ideas"
    }


def generate_opinion(state: AnalysisState) -> AnalysisState:
    """Generate a personal opinion about the post"""
    print("  [Node] Generating opinion...")
    
    prompt = create_analysis_prompt(state["post_data"])
    system_prompt = """You are a thoughtful commentator. Based on the Reddit post and its discussion, provide a personal opinion 
    or perspective on the topic. This should be a thoughtful, balanced opinion (2-3 sentences)."""
    
    messages = [
        SystemMessage(content=system_prompt),
        HumanMessage(content=prompt + "\n\nWhat is your opinion on this topic?")
    ]
    
    response = llm.invoke(messages)
    opinion = response.content.strip()
    
    return {
        **state,
        "opinion": opinion,
        "current_node": "opinion"
    }


def perform_web_search(state: AnalysisState) -> AnalysisState:
    """Perform web search about the main topic"""
    print("  [Node] Performing web search...")
    
    # Check if Tavily tool or client is available
    if tavily_tool is None and tavily_client is None:
        print("  [Info] Web search skipped (Tavily API key not configured)")
        return {
            **state,
            "web_search": [{"note": "Web search disabled - TAVILY_API_KEY not configured"}],
            "current_node": "web_search"
        }
    
    # Extract main topic from title or summary
    title = state["post_data"].get("title", "")
    summary = state.get("summary", "")
    
    # Use title as search query, or first sentence of summary
    search_query = title if title else summary.split(".")[0]
    
    web_search = []
    
    # Try using Tavily client directly first (more reliable)
    if tavily_client is not None:
        try:
            response = tavily_client.search(query=search_query, max_results=3)
            if response and "results" in response:
                for result in response["results"]:
                    web_search.append({
                        "title": result.get("title", ""),
                        "url": result.get("url", ""),
                        "content": result.get("content", "")[:500] if result.get("content") else ""
                    })
            elif response:
                # Handle case where response is a list directly
                for result in response if isinstance(response, list) else [response]:
                    if isinstance(result, dict):
                        web_search.append({
                            "title": result.get("title", ""),
                            "url": result.get("url", ""),
                            "content": result.get("content", "")[:500] if result.get("content") else ""
                        })
        except Exception as e:
            print(f"  [Warning] Tavily client search failed: {e}")
            # Fall through to try TavilySearch tool
    
    # If still no results, add a note
    if not web_search:
        web_search = [{"note": "No search results returned"}]
    
    return {
        **state,
        "web_search": web_search,
        "current_node": "web_search"
    }


def create_workflow():
    """Create the LangGraph workflow"""
    workflow = StateGraph(AnalysisState)
    
    # Add nodes
    workflow.add_node("sentiment", analyze_sentiment)
    workflow.add_node("personality", analyze_personality)
    workflow.add_node("summary", generate_summary)
    workflow.add_node("core_ideas", extract_core_ideas)
    workflow.add_node("opinion", generate_opinion)
    workflow.add_node("web_search", perform_web_search)
    
    # Set entry point
    workflow.set_entry_point("sentiment")
    
    # Define flow: sentiment -> personality -> summary -> core_ideas -> opinion -> web_search -> END
    workflow.add_edge("sentiment", "personality")
    workflow.add_edge("personality", "summary")
    workflow.add_edge("summary", "core_ideas")
    workflow.add_edge("core_ideas", "opinion")
    workflow.add_edge("opinion", "web_search")
    workflow.add_edge("web_search", END)
    
    return workflow.compile()


def read_post_file(file_path: Path) -> dict:
    """Read a post JSON file"""
    with open(file_path, 'r', encoding='utf-8') as f:
        return json.load(f)


def write_output_file(output_path: Path, analysis_result: dict):
    """Write analysis result to JSON file"""
    output_data = {
        "summary": analysis_result.get("summary", ""),
        "sentiment": analysis_result.get("sentiment", ""),
        "personality": analysis_result.get("personality", ""),
        "coreIdeas": analysis_result.get("core_ideas", []),
        "opinion": analysis_result.get("opinion", ""),
        "web_search": analysis_result.get("web_search", [])
    }
    
    with open(output_path, 'w', encoding='utf-8') as f:
        json.dump(output_data, f, indent=2, ensure_ascii=False)


def generate_combined_summary(all_analyses: list) -> dict:
    """Generate a combined summary analysis of all posts"""
    print("\n[Summary] Generating combined analysis of all posts...")
    
    # Prepare combined data for analysis
    combined_data = {
        "total_posts": len(all_analyses),
        "posts": []
    }
    
    for analysis in all_analyses:
        combined_data["posts"].append({
            "title": analysis.get("postTitle", ""),
            "subreddit": analysis.get("subreddit", ""),
            "summary": analysis.get("summary", ""),
            "sentiment": analysis.get("sentiment", ""),
            "personality": analysis.get("personality", ""),
            "coreIdeas": analysis.get("coreIdeas", []),
            "opinion": analysis.get("opinion", "")
        })
    
    # Extract core ideas from all posts
    all_core_ideas = []
    for post in combined_data["posts"]:
        all_core_ideas.extend(post.get("coreIdeas", []))
    # Remove duplicates while preserving order
    unique_core_ideas = []
    seen = set()
    for idea in all_core_ideas:
        if idea not in seen:
            unique_core_ideas.append(idea)
            seen.add(idea)
    
    # Combine web search results (if any)
    all_web_searches = []
    for analysis in all_analyses:
        web_search = analysis.get("web_search", [])
        if web_search and not (len(web_search) == 1 and "error" in web_search[0]):
            all_web_searches.extend(web_search)
    
    # Get structured responses by asking specific questions
    print("  [Summary] Extracting structured insights...")
    
    # Initialize combined summary structure
    combined_summary = {
        "summary": "",
        "sentiment": "",
        "personality": "",
        "coreIdeas": unique_core_ideas[:10],  # Top unique core ideas
        "opinion": "",
        "web_search": all_web_searches[:5] if all_web_searches else []  # Combined web searches
    }
    
    # Get overall summary
    summary_prompt = f"""Based on these {len(all_analyses)} Reddit posts:
{chr(10).join([f"- {p['title']} ({p['subreddit']})" for p in combined_data['posts']])}

Provide a concise 3-4 sentence summary that captures the main themes and topics across all posts."""
    
    summary_response = llm.invoke([
        SystemMessage(content="You are a content summarizer."),
        HumanMessage(content=summary_prompt)
    ])
    combined_summary["summary"] = summary_response.content.strip()
    
    # Get overall sentiment
    sentiment_prompt = f"""Based on the sentiment analysis of {len(all_analyses)} Reddit posts, 
    what is the overall sentiment across all posts? Consider the individual sentiments:
{chr(10).join([f"- {p['title']}: {p['sentiment'][:100]}..." for p in combined_data['posts']])}

Provide a single word or short phrase describing the overall sentiment."""
    
    sentiment_response = llm.invoke([
        SystemMessage(content="You are a sentiment analyst."),
        HumanMessage(content=sentiment_prompt)
    ])
    combined_summary["sentiment"] = sentiment_response.content.strip()
    
    # Get overall personality
    personality_prompt = f"""Based on the personality analysis of {len(all_analyses)} Reddit posts,
    what are the overall personality traits and characteristics across all posts? Consider:
{chr(10).join([f"- {p['title']}: {p['personality'][:150]}..." for p in combined_data['posts']])}

Provide a brief description (2-3 sentences) of the overall personality profile."""
    
    personality_response = llm.invoke([
        SystemMessage(content="You are a personality analyst."),
        HumanMessage(content=personality_prompt)
    ])
    combined_summary["personality"] = personality_response.content.strip()
    
    # Get overall opinion (including web search results)
    # Format web search results for the prompt
    web_search_context = ""
    if all_web_searches:
        web_search_items = []
        for ws in all_web_searches[:5]:  # Limit to top 5 results
            if isinstance(ws, dict) and "note" not in ws:
                title = ws.get("title", "")
                content = ws.get("content", "")
                if title or content:
                    web_search_items.append(f"  - {title}: {content[:200]}")
        if web_search_items:
            web_search_context = f"\n\nAdditional context from web search:\n{chr(10).join(web_search_items)}"
    
    opinion_prompt = f"""Based on {len(all_analyses)} Reddit posts about related topics,
    provide a thoughtful overall opinion or perspective. Consider the individual opinions:
{chr(10).join([f"- {p['title']}: {p['opinion'][:150]}..." for p in combined_data['posts']])}{web_search_context}

Provide a balanced, thoughtful opinion that takes into account both the Reddit post discussions AND the additional context from web search results."""
    
    opinion_response = llm.invoke([
        SystemMessage(content="You are a thoughtful commentator. When forming your opinion, consider both the Reddit post content and any additional context from web search results."),
        HumanMessage(content=opinion_prompt)
    ])
    combined_summary["opinion"] = opinion_response.content.strip()
    
    print("  ✓ Combined summary generated")
    
    return combined_summary


def process_posts(posts_dir: Path, output_dir: Path):
    """Process all post JSON files in the directory and generate individual analysis files plus a combined summary file"""
    posts_dir = Path(posts_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    
    # Find all JSON files
    post_files = list(posts_dir.glob("*.json"))
    
    if not post_files:
        print(f"No JSON files found in {posts_dir}")
        return
    
    print(f"Found {len(post_files)} post file(s) to process\n")
    
    # Create workflow
    workflow = create_workflow()
    
    # Collect all analyses
    all_analyses = []
    
    # Process each post
    for i, post_file in enumerate(post_files, 1):
        print(f"[{i}/{len(post_files)}] Processing: {post_file.name}")
        
        try:
            # Read post data
            post_data = read_post_file(post_file)
            
            # Initialize state
            initial_state = AnalysisState(
                post_data=post_data,
                messages=[],
                summary="",
                sentiment="",
                personality="",
                opinion="",
                web_search=[],
                core_ideas=[],
                current_node=""
            )
            
            # Run workflow
            result = workflow.invoke(initial_state)
            
            # Write individual output file for this post
            output_filename = f"{post_file.stem}_analysis.json"
            output_path = output_dir / output_filename
            write_output_file(output_path, result)
            
            # Collect analysis result with post metadata for summary
            analysis_entry = {
                "postId": post_data.get("id", ""),
                "postTitle": post_data.get("title", ""),
                "postAuthor": post_data.get("author", ""),
                "subreddit": post_data.get("subreddit", ""),
                "summary": result.get("summary", ""),
                "sentiment": result.get("sentiment", ""),
                "personality": result.get("personality", ""),
                "coreIdeas": result.get("core_ideas", []),
                "opinion": result.get("opinion", ""),
                "web_search": result.get("web_search", [])
            }
            all_analyses.append(analysis_entry)
            
            print(f"  ✓ Analysis complete: {output_filename}\n")
            
        except Exception as e:
            print(f"  ✗ Error processing {post_file.name}: {e}\n")
            continue
    
    # Generate combined summary of all posts
    combined_summary = None
    if all_analyses:
        try:
            combined_summary = generate_combined_summary(all_analyses)
        except Exception as e:
            print(f"  ✗ Error generating combined summary: {e}")
            combined_summary = None
    
    # Write combined summary file
    if all_analyses and combined_summary:
        summary_output_path = output_dir / "posts_summary.json"
        with open(summary_output_path, 'w', encoding='utf-8') as f:
            json.dump(combined_summary, f, indent=2, ensure_ascii=False)
        print(f"\n✓ Combined summary file generated: {summary_output_path}")
        print(f"  Total posts analyzed: {len(all_analyses)}")
    
    print("\nAll posts processed!")


def main():
    """Main entry point"""
    # Get paths
    project_root = Path(__file__).parent.parent
    posts_dir = project_root / "assets" / "posts"
    output_dir = project_root / "assets" / "posts" / "output"
    
    print("=" * 60)
    print("Post Analysis Agent - LangGraph Workflow")
    print("=" * 60)
    print(f"Posts directory: {posts_dir}")
    print(f"Output directory: {output_dir}\n")
    
    # Process posts
    process_posts(posts_dir, output_dir)


if __name__ == "__main__":
    main()

