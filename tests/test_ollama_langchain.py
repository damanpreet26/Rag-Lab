import ollama
from langchain_community.llms import Ollama

def test_ollama_phi3():
    """Test if Ollama is installed and phi3 model is available"""
    try:
        # Initialize Ollama LLM with phi3 model
        llm = Ollama(model="phi3")
        
        # Test with a simple prompt
        response = llm.invoke("Hello, what is 2+2?")
        print("✓ Ollama is installed and phi3 model is working")
        print(f"Response: {response}")
        
        return True
    except Exception as e:
        print(f"✗ Error: {e}")
        print("Ollama may not be installed or phi3 model not available")
        return False

if __name__ == "__main__":
    test_ollama_phi3()
    
    
    