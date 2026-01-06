#!/usr/bin/env python3
"""
Test script to verify AI Agent configuration is working correctly.
Run this to test your LLM and embeddings setup.
"""

from config import ModelConfig, get_llm, get_embeddings, print_config_info


def test_llm():
    """Test LLM is working"""
    print("\n🧪 Testing LLM...")
    try:
        llm = get_llm()
        response = llm.invoke("Say 'Configuration test successful!' in one line.")
        print(f"✓ LLM Response: {response.content if hasattr(response, 'content') else response}")
        return True
    except Exception as e:
        print(f"✗ LLM Test Failed: {e}")
        return False


def test_embeddings():
    """Test embeddings are working"""
    print("\n🧪 Testing Embeddings...")
    try:
        embeddings = get_embeddings()
        test_text = "This is a test sentence for embeddings."
        result = embeddings.embed_query(test_text)
        print(f"✓ Embeddings Working (dimension: {len(result)})")
        return True
    except Exception as e:
        print(f"✗ Embeddings Test Failed: {e}")
        return False


def test_structured_output():
    """Test structured output with Pydantic"""
    print("\n🧪 Testing Structured Output...")
    try:
        from pydantic import BaseModel, Field
        
        class TestOutput(BaseModel):
            message: str = Field(description="A test message")
            number: int = Field(description="A test number")
        
        llm = get_llm()
        structured_llm = llm.with_structured_output(TestOutput)
        
        result = structured_llm.invoke("Generate a test message and the number 42")
        print(f"✓ Structured Output: {result.message}, {result.number}")
        return True
    except Exception as e:
        print(f"✗ Structured Output Test Failed: {e}")
        return False


def main():
    """Run all tests"""
    print("=" * 70)
    print("AI Agent Configuration Test")
    print("=" * 70)
    
    # Print configuration
    print_config_info()
    
    # Validate configuration
    is_valid, message = ModelConfig.validate()
    if not is_valid:
        print(f"❌ Configuration Error: {message}")
        print("\nPlease run: python setup_env.py")
        return
    
    # Run tests
    results = []
    results.append(("LLM", test_llm()))
    results.append(("Embeddings", test_embeddings()))
    results.append(("Structured Output", test_structured_output()))
    
    # Summary
    print("\n" + "=" * 70)
    print("Test Summary")
    print("=" * 70)
    
    passed = sum(1 for _, result in results if result)
    total = len(results)
    
    for test_name, result in results:
        status = "✓ PASS" if result else "✗ FAIL"
        print(f"{test_name:20s} {status}")
    
    print("=" * 70)
    print(f"Result: {passed}/{total} tests passed")
    
    if passed == total:
        print("\n✓ All tests passed! Your configuration is working correctly.")
        print("\nYou can now run the agents:")
        print("  python agt/script-agt.py")
        print("  python agt/post-agt.py")
        print("  python agt/fandom-agt.py")
        print("  python agt/analyist-agt.py")
    else:
        print("\n⚠️  Some tests failed. Please check your configuration.")
        print("\nTroubleshooting:")
        if ModelConfig.MODEL_PROVIDER == "ollama":
            print("  - Make sure Ollama is running: ollama serve")
            print("  - Check models are downloaded: ollama list")
        elif ModelConfig.MODEL_PROVIDER == "gemini":
            print("  - Verify your GOOGLE_API_KEY is correct")
            print("  - Check you have API quota available")
        elif ModelConfig.MODEL_PROVIDER == "openai":
            print("  - Verify your OPENAI_API_KEY is correct")
            print("  - Check you have API credits available")
            print("  - Visit: https://platform.openai.com/usage")
    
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

