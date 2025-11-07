# Setup Guide

This guide will help you set up the DeepEval Metrics project from scratch.

## Prerequisites

- Python 3.8 or higher
- pip (Python package manager)
- Git (for cloning the repository)
- OpenAI API key (required)
- FAISS vector store with your documents (for RAG evaluation)

## Quick Start

### 1. Clone the Repository

```bash
git clone <repository-url>
cd DeepEval_main_metrics
```

### 2. Create Virtual Environment

```bash
# Create virtual environment
python -m venv venv

# Activate it
# On Windows:
.\venv\Scripts\activate

# On Linux/Mac:
source venv/bin/activate
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment

```bash
# Copy example environment file
cp .env.example .env

# Edit .env with your settings
# - Add your OpenAI API key
# - Set path to your vector store
# - Configure other settings as needed
```

### 5. Prepare Your Data

#### RAG Questions File

Create `rag_questions.json` from the example:

```bash
cp rag_questions.json.example rag_questions.json
```

Edit `rag_questions.json` with your actual questions. Format:

```json
{
	"Question 1": [
		["Your question here"],
		["Expected context/reference answer"],
		["Actual model output"],
		["model-name-used"]
	]
}
```

#### Vector Store

You need a pre-built FAISS vector store. If you don't have one:

```python
# Example: Create a vector store from documents
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings
from langchain_community.document_loaders import TextLoader

# Load your documents
loader = TextLoader("your_documents.txt")
documents = loader.load()

# Create embeddings
embeddings = OpenAIEmbeddings()

# Create and save vector store
vector_store = FAISS.from_documents(documents, embeddings)
vector_store.save_local("./data/vector_store")
```

Then update `VECTOR_STORE_PATH` in `.env` to point to this directory.

## Configuration Details

### Environment Variables

All configuration is done via `.env` file. See `.env.example` for all available options.

#### Required Variables:

```bash
# OpenAI API key (required for embeddings)
OPENAI_API_KEY=your-key-here

# Path to your vector store
VECTOR_STORE_PATH=/path/to/your/vector_store
```

#### Optional Variables:

```bash
# Alternative LLM provider
DEEPINFRA_API_KEY=your-key-here

# LangSmith tracing
LANGSMITH_API_KEY=your-key-here

# LLM settings
DEFAULT_TEMPERATURE=0
DEFAULT_MAX_TOKENS=1000

# Retriever settings
RETRIEVER_TOP_K=2
RETRIEVER_SEARCH_TYPE=similarity
```

### Project Structure

```
DeepEval_main_metrics/
├── agentic/                    # Agentic tool tracking
│   ├── metrics/               # DeepEval metrics evaluator
│   ├── langsmith_tracking/    # LangSmith integration
│   ├── utils/                 # Helper utilities
│   └── example_*.py           # Usage examples
├── mcp_tests/                  # MCP server tests
│   ├── metrics/               # MCP-specific metrics
│   ├── langsmith_tracking/    # LangSmith for MCP
│   └── example_*.py           # MCP examples
├── rag_metrics/                # RAG evaluation tests
│   └── test_*.py              # Metric tests
├── metrics/                    # Core RAG metrics
│   ├── answer_relevancy.py
│   ├── faithfulness.py
│   ├── contextual_*.py
│   └── factories.py
├── config.py                   # Project configuration
├── retriever.py                # Vector store retriever
├── retrieval_context.py        # RAG chain (LCEL)
├── eval_dataset.py             # Evaluation dataset
└── requirements.txt            # Python dependencies
```

## Running Tests

### RAG Metrics

Test individual metrics:

```bash
# Test answer relevancy
deepeval test run rag_metrics/test_answer_relevancy.py

# Test faithfulness
deepeval test run rag_metrics/test_faithfulness.py

# Test contextual metrics
deepeval test run rag_metrics/test_contextual_precision.py
deepeval test run rag_metrics/test_contextual_recall.py
deepeval test run rag_metrics/test_contextual_relevancy.py
```

Run all RAG tests:

```bash
deepeval test run rag_metrics/
```

### Agentic Tool Tracking

```bash
# Basic tool tracking
python agentic/example_tool_tracking.py

# With LangSmith integration
python agentic/example_tool_tracking_langsmith.py
```

### MCP Tests

```bash
# Basic checkpointer example
python mcp_tests/example_checkpointer.py

# With LangSmith
python mcp_tests/example_langsmith.py
```

## Common Issues

### Issue: Module not found errors

**Solution**: Make sure virtual environment is activated and dependencies are installed:

```bash
# Activate venv
source venv/bin/activate  # Linux/Mac
.\venv\Scripts\activate    # Windows

# Install dependencies
pip install -r requirements.txt
```

### Issue: Vector store not found

**Solution**: Check `VECTOR_STORE_PATH` in `.env` points to correct directory:

```bash
# Verify path exists
ls -la $VECTOR_STORE_PATH  # Linux/Mac
dir %VECTOR_STORE_PATH%    # Windows
```

### Issue: OpenAI API key error

**Solution**: Ensure API key is set in `.env`:

```bash
# Check if key is loaded
python -c "from config import APIKeys; print('Key set:', bool(APIKeys.OPENAI_API_KEY))"
```

### Issue: FAISS not installed

**Solution**: Install faiss-cpu:

```bash
pip install faiss-cpu
```

For GPU support (requires NVIDIA GPU + CUDA):

```bash
pip install faiss-gpu
```

## Verifying Setup

Run this verification script:

```python
# verify_setup.py
import os
from pathlib import Path

print("🔍 Verifying setup...\n")

# Check Python version
import sys
print(f"✓ Python version: {sys.version.split()[0]}")

# Check required packages
packages = [
    'deepeval',
    'langchain',
    'langchain_core',
    'langchain_community',
    'openai',
    'faiss'
]

for pkg in packages:
    try:
        __import__(pkg)
        print(f"✓ {pkg} installed")
    except ImportError:
        print(f"✗ {pkg} NOT installed")

# Check .env file
if Path('.env').exists():
    print("✓ .env file exists")
else:
    print("✗ .env file NOT found")

# Check API key
from config import APIKeys
if APIKeys.OPENAI_API_KEY:
    print("✓ OpenAI API key configured")
else:
    print("✗ OpenAI API key NOT configured")

# Check vector store
from config import Paths
if Paths.VECTOR_STORE_PATH.exists():
    print(f"✓ Vector store found at {Paths.VECTOR_STORE_PATH}")
else:
    print(f"✗ Vector store NOT found at {Paths.VECTOR_STORE_PATH}")

print("\n✅ Setup verification complete!")
```

Run it:

```bash
python verify_setup.py
```

## Next Steps

1. **Create your vector store** with your documents
2. **Add your questions** to `rag_questions.json`
3. **Run RAG metrics tests** to evaluate your system
4. **Explore examples** in `agentic/` and `mcp_tests/`
5. **Customize metrics** in `metrics/` as needed

## Additional Resources

- [DeepEval Documentation](https://docs.deepeval.com/)
- [LangChain Documentation](https://python.langchain.com/)
- [FAISS Documentation](https://github.com/facebookresearch/faiss/wiki)
- [Project README](README.md)

## Getting Help

If you encounter issues:

1. Check this SETUP guide
2. Review error messages carefully
3. Verify all environment variables are set
4. Check that file paths are correct
5. Ensure virtual environment is activated

## License

[Add your license here]
