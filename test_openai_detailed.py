#!/usr/bin/env python3
"""
Detailed OpenAI integration test
Tests real-world scenarios similar to what the agents will do
"""

import time
from config import get_llm, get_embeddings, print_config_info, ModelConfig
from langchain_core.vectorstores import InMemoryVectorStore
from pydantic import BaseModel, Field


def test_basic_completion():
    """Test basic text completion"""
    print("\n🧪 Test 1: Basic Text Completion")
    print("-" * 60)
    
    try:
        llm = get_llm()
        
        prompt = "Escribe una frase corta sobre inteligencia artificial en español."
        
        start = time.time()
        response = llm.invoke(prompt)
        elapsed = time.time() - start
        
        print(f"✓ Response: {response.content}")
        print(f"✓ Time: {elapsed:.2f}s")
        return True
    except Exception as e:
        print(f"✗ Error: {e}")
        return False


def test_structured_extraction():
    """Test structured data extraction (like the agents do)"""
    print("\n🧪 Test 2: Structured Data Extraction")
    print("-" * 60)
    
    class MovieCharacter(BaseModel):
        """A movie character"""
        name: str = Field(description="Character name")
        personality: str = Field(description="Brief personality description")
        role: str = Field(description="Role in the story")
    
    try:
        llm = get_llm()
        structured_llm = llm.with_structured_output(MovieCharacter)
        
        prompt = """Based on this description, extract character information:
        
        'John Wick is a legendary assassin who comes out of retirement. He's skilled, 
        determined, and driven by revenge after the death of his dog. He's the protagonist.'
        """
        
        start = time.time()
        result = structured_llm.invoke(prompt)
        elapsed = time.time() - start
        
        print(f"✓ Name: {result.name}")
        print(f"✓ Personality: {result.personality}")
        print(f"✓ Role: {result.role}")
        print(f"✓ Time: {elapsed:.2f}s")
        return True
    except Exception as e:
        print(f"✗ Error: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_embeddings_similarity():
    """Test embeddings and similarity search (like vectorstore)"""
    print("\n🧪 Test 3: Embeddings & Similarity Search")
    print("-" * 60)
    
    try:
        embeddings = get_embeddings()
        
        # Create sample documents (like the agents do)
        documents = [
            "John Wick is a skilled assassin seeking revenge.",
            "The Matrix is a science fiction movie about reality.",
            "Deadpool is a comedic superhero with regenerative powers.",
            "Star Wars is an epic space opera saga.",
        ]
        
        # Create vectorstore
        print("  Creating vectorstore...")
        vectorstore = InMemoryVectorStore.from_texts(documents, embeddings)
        
        # Test similarity search
        query = "Tell me about action movie characters"
        
        start = time.time()
        results = vectorstore.similarity_search(query, k=2)
        elapsed = time.time() - start
        
        print(f"✓ Query: '{query}'")
        print(f"✓ Top results:")
        for i, doc in enumerate(results, 1):
            print(f"  {i}. {doc.page_content}")
        print(f"✓ Time: {elapsed:.2f}s")
        return True
    except Exception as e:
        print(f"✗ Error: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_complex_analysis():
    """Test complex analysis (similar to post/script agents)"""
    print("\n🧪 Test 4: Complex Text Analysis")
    print("-" * 60)
    
    class TextAnalysis(BaseModel):
        """Analysis of a text"""
        summary: str = Field(description="Brief summary in 2 sentences")
        sentiment: str = Field(description="Overall sentiment (positive/negative/neutral)")
        main_topics: list[str] = Field(description="List of 2-3 main topics")
    
    try:
        llm = get_llm()
        structured_llm = llm.with_structured_output(TextAnalysis)
        
        text = """
        The new AI models are incredibly powerful and accessible. They can understand 
        context, generate creative content, and solve complex problems. However, there 
        are concerns about ethical use, bias, and the potential impact on jobs. The 
        technology is advancing rapidly, and society needs to adapt responsibly.
        """
        
        prompt = f"Analyze this text:\n\n{text}\n\nProvide summary, sentiment, and main topics."
        
        start = time.time()
        result = structured_llm.invoke(prompt)
        elapsed = time.time() - start
        
        print(f"✓ Summary: {result.summary}")
        print(f"✓ Sentiment: {result.sentiment}")
        print(f"✓ Main Topics:")
        for topic in result.main_topics:
            print(f"  - {topic}")
        print(f"✓ Time: {elapsed:.2f}s")
        return True
    except Exception as e:
        print(f"✗ Error: {e}")
        import traceback
        traceback.print_exc()
        return False


def test_spanish_support():
    """Test Spanish language support"""
    print("\n🧪 Test 5: Spanish Language Support")
    print("-" * 60)
    
    class PersonajeAnalisis(BaseModel):
        """Análisis de un personaje"""
        nombre: str = Field(description="Nombre del personaje")
        descripcion: str = Field(description="Descripción breve del personaje")
    
    try:
        llm = get_llm()
        structured_llm = llm.with_structured_output(PersonajeAnalisis)
        
        prompt = """Analiza este personaje en español:
        
        'El Principito es un niño que vive en un pequeño asteroide. Es curioso, 
        inocente y hace preguntas profundas sobre la vida y el amor.'
        """
        
        start = time.time()
        result = structured_llm.invoke(prompt)
        elapsed = time.time() - start
        
        print(f"✓ Nombre: {result.nombre}")
        print(f"✓ Descripción: {result.descripcion}")
        print(f"✓ Time: {elapsed:.2f}s")
        return True
    except Exception as e:
        print(f"✗ Error: {e}")
        import traceback
        traceback.print_exc()
        return False


def main():
    """Run all detailed tests"""
    print("=" * 70)
    print("Detailed OpenAI Integration Test")
    print("=" * 70)
    
    # Print configuration
    print_config_info()
    
    # Validate
    is_valid, message = ModelConfig.validate()
    if not is_valid:
        print(f"❌ Configuration Error: {message}")
        return
    
    # Run tests
    results = []
    results.append(("Basic Completion", test_basic_completion()))
    results.append(("Structured Extraction", test_structured_extraction()))
    results.append(("Embeddings & Similarity", test_embeddings_similarity()))
    results.append(("Complex Analysis", test_complex_analysis()))
    results.append(("Spanish Support", test_spanish_support()))
    
    # Summary
    print("\n" + "=" * 70)
    print("Test Summary")
    print("=" * 70)
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for test_name, result in results:
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"{test_name:30s} {status}")
    
    print("=" * 70)
    print(f"Result: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n🎉 All tests passed! OpenAI integration is fully functional.")
        print("\n✅ Your agents are ready to:")
        print("  - Extract structured data from PDFs")
        print("  - Analyze Reddit posts and comments")
        print("  - Generate fandom descriptions")
        print("  - Create product catalogs")
        print("\n🚀 Run the agents:")
        print("  .venv/bin/python agt/script-agt.py")
        print("  .venv/bin/python agt/post-agt.py")
        print("  .venv/bin/python agt/fandom-agt.py")
        print("  .venv/bin/python agt/analyist-agt.py")
    else:
        print(f"\n⚠️  {total - passed} test(s) failed. Check errors above.")
    
    print()


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        print("\n\nTest cancelled.")
    except Exception as e:
        print(f"\n❌ Unexpected error: {e}")
        import traceback
        traceback.print_exc()

