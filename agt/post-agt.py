"""
Post Analysis Agent - LangGraph Workflow
Analyzes Reddit posts and comments to extract sentiment, personality, summary, and opinion information.
"""

import json
import sys
from pathlib import Path
from typing import TypedDict, Annotated, Sequence, List
from operator import add

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langgraph.graph import StateGraph, END
from langgraph.graph.message import add_messages
from dotenv import load_dotenv
from pydantic import BaseModel, Field

# Add parent directory to path to import config
sys.path.insert(0, str(Path(__file__).parent.parent))
from config import get_llm, print_config_info

# Load environment variables
load_dotenv()

# Initialize LLM using configuration
llm = get_llm(temperature=0.7)


# Pydantic models for structured output
class SentimentAnalysis(BaseModel):
    """Sentiment analysis result"""
    sentiment: str = Field(description="Overall sentiment of the post and comments (e.g., 'positive', 'negative', 'neutral', 'mixed', 'controversial')")


class PersonalityAnalysis(BaseModel):
    """Personality analysis result"""
    personality: str = Field(description="Brief description (2-3 sentences) of the personality profile based on writing style, tone, and content")


class SummaryAnalysis(BaseModel):
    """Summary analysis result"""
    summary: str = Field(description="Concise but comprehensive summary of the Reddit post, including main topic, key points, and important context from comments (3-4 sentences)")


class CoreIdeasAnalysis(BaseModel):
    """Core ideas extraction result"""
    core_ideas: List[str] = Field(description="List of main core ideas or themes from the post and comments (3-5 ideas total)")


class OpinionAnalysis(BaseModel):
    """Opinion analysis result"""
    opinion: str = Field(description="Thoughtful, balanced personal opinion or perspective on the topic (2-3 sentences)")


class CombinedSummaryData(BaseModel):
    """Combined summary data for multiple posts"""
    summary: str = Field(description="Concise 3-4 sentence summary that captures the main themes and topics across all posts")
    sentiment: str = Field(description="Overall sentiment across all posts (single word or short phrase)")
    personality: str = Field(description="Overall personality traits and characteristics across all posts (2-3 sentences)")
    coreIdeas: List[str] = Field(description="List of unique core ideas from all posts")
    opinion: str = Field(description="Balanced, thoughtful overall opinion based on the Reddit post discussions")


class AnalysisState(TypedDict):
    """State for the analysis workflow"""
    post_data: dict
    messages: Annotated[Sequence[BaseMessage], add_messages]
    summary: str
    sentiment: str
    personality: str
    opinion: str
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
    """Analyze sentiment of the post and comments using structured output"""
    print("  [Node] Analyzing sentiment...")
    
    prompt = create_analysis_prompt(state["post_data"])
    full_prompt = f"""{prompt}

Analyze the overall sentiment of the Reddit post and its comments. Consider both the post content and the comments. Provide a single word or short phrase describing the sentiment (e.g., "positive", "negative", "neutral", "mixed", "controversial")."""
    
    try:
        # Use structured output LLM
        structured_llm = llm.with_structured_output(SentimentAnalysis)
        result = structured_llm.invoke(full_prompt)
        sentiment = result.sentiment
    except Exception as e:
        print(f"  [Error] Failed to analyze sentiment: {e}")
        import traceback
        traceback.print_exc()
        sentiment = "unknown"
    
    return {
        **state,
        "sentiment": sentiment,
        "current_node": "sentiment"
    }


def analyze_personality(state: AnalysisState) -> AnalysisState:
    """Analyze personality traits from the post and comments using structured output"""
    print("  [Node] Analyzing personality...")
    
    prompt = create_analysis_prompt(state["post_data"])
    full_prompt = f"""{prompt}

Based on the writing style, tone, and content of the post and comments, identify key personality traits or characteristics. Provide a brief description (2-3 sentences) of the personality profile."""
    
    try:
        # Use structured output LLM
        structured_llm = llm.with_structured_output(PersonalityAnalysis)
        result = structured_llm.invoke(full_prompt)
        personality = result.personality
    except Exception as e:
        print(f"  [Error] Failed to analyze personality: {e}")
        import traceback
        traceback.print_exc()
        personality = "Not analyzed"
    
    return {
        **state,
        "personality": personality,
        "current_node": "personality"
    }


def generate_summary(state: AnalysisState) -> AnalysisState:
    """Generate a general summary of the post using structured output"""
    print("  [Node] Generating summary...")
    
    prompt = create_analysis_prompt(state["post_data"])
    full_prompt = f"""{prompt}

Create a concise but comprehensive summary of the Reddit post, including the main topic, key points, and important context from comments. Keep it to 3-4 sentences."""
    
    try:
        # Use structured output LLM
        structured_llm = llm.with_structured_output(SummaryAnalysis)
        result = structured_llm.invoke(full_prompt)
        summary = result.summary
    except Exception as e:
        print(f"  [Error] Failed to generate summary: {e}")
        import traceback
        traceback.print_exc()
        summary = "Summary not available"
    
    return {
        **state,
        "summary": summary,
        "current_node": "summary"
    }


def extract_core_ideas(state: AnalysisState) -> AnalysisState:
    """Extract core ideas from the post using structured output"""
    print("  [Node] Extracting core ideas...")
    
    prompt = create_analysis_prompt(state["post_data"])
    full_prompt = f"""{prompt}

Identify the main core ideas or themes from this Reddit post and its comments. Extract 3-5 core ideas total."""
    
    try:
        # Use structured output LLM - no parsing needed!
        structured_llm = llm.with_structured_output(CoreIdeasAnalysis)
        result = structured_llm.invoke(full_prompt)
        core_ideas = result.core_ideas
        if not isinstance(core_ideas, list):
            core_ideas = [str(core_ideas)] if core_ideas else []
    except Exception as e:
        print(f"  [Error] Failed to extract core ideas: {e}")
        import traceback
        traceback.print_exc()
        core_ideas = []
    
    return {
        **state,
        "core_ideas": core_ideas,
        "current_node": "core_ideas"
    }


def generate_opinion(state: AnalysisState) -> AnalysisState:
    """Generate a personal opinion about the post using structured output"""
    print("  [Node] Generating opinion...")
    
    prompt = create_analysis_prompt(state["post_data"])
    full_prompt = f"""{prompt}

Based on the Reddit post and its discussion, provide a personal opinion or perspective on the topic. This should be a thoughtful, balanced opinion (2-3 sentences)."""
    
    try:
        # Use structured output LLM
        structured_llm = llm.with_structured_output(OpinionAnalysis)
        result = structured_llm.invoke(full_prompt)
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


def create_workflow():
    """Create the LangGraph workflow"""
    workflow = StateGraph(AnalysisState)
    
    # Add nodes
    workflow.add_node("sentiment", analyze_sentiment)
    workflow.add_node("personality", analyze_personality)
    workflow.add_node("summary", generate_summary)
    workflow.add_node("core_ideas", extract_core_ideas)
    workflow.add_node("opinion", generate_opinion)
    
    # Set entry point
    workflow.set_entry_point("sentiment")
    
    # Define flow: sentiment -> personality -> summary -> core_ideas -> opinion -> END
    workflow.add_edge("sentiment", "personality")
    workflow.add_edge("personality", "summary")
    workflow.add_edge("summary", "core_ideas")
    workflow.add_edge("core_ideas", "opinion")
    workflow.add_edge("opinion", END)
    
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
        "opinion": analysis_result.get("opinion", "")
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
    
    # Get structured responses by asking specific questions
    print("  [Summary] Extracting structured insights...")
    
    # Initialize combined summary structure
    combined_summary = {
        "summary": "",
        "sentiment": "",
        "personality": "",
        "coreIdeas": unique_core_ideas[:10],  # Top unique core ideas
        "opinion": ""
    }
    
    # Use structured output for combined summary
    combined_prompt = f"""Based on these {len(all_analyses)} Reddit posts:
{chr(10).join([f"- {p['title']} ({p['subreddit']})" for p in combined_data['posts']])}

Individual analyses:
{chr(10).join([f"Post: {p['title']}\n  Sentiment: {p['sentiment'][:100]}...\n  Personality: {p['personality'][:150]}...\n  Opinion: {p['opinion'][:150]}..." for p in combined_data['posts']])}

Generate a comprehensive combined analysis including:
- summary: A concise 3-4 sentence summary that captures the main themes and topics across all posts
- sentiment: Overall sentiment across all posts (single word or short phrase)
- personality: Overall personality traits and characteristics across all posts (2-3 sentences)
- opinion: Balanced, thoughtful overall opinion based on the Reddit post discussions"""
    
    try:
        # Use structured output LLM
        structured_llm = llm.with_structured_output(CombinedSummaryData)
        result = structured_llm.invoke(combined_prompt)
        
        # Update combined_summary with structured result
        combined_summary["summary"] = result.summary
        combined_summary["sentiment"] = result.sentiment
        combined_summary["personality"] = result.personality
        combined_summary["opinion"] = result.opinion
        # Merge core ideas (keep unique ones from result)
        result_ideas = set(result.coreIdeas)
        existing_ideas = set(combined_summary["coreIdeas"])
        combined_summary["coreIdeas"] = list(result_ideas.union(existing_ideas))[:10]
    except Exception as e:
        print(f"  [Error] Failed to generate combined summary with structured output: {e}")
        import traceback
        traceback.print_exc()
        # Keep existing fallback values
    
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
                "opinion": result.get("opinion", "")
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
    # Print configuration
    print_config_info()
    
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

