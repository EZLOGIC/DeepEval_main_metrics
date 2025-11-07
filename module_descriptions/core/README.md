# Core Modules

## Overview

The **Core** modules provide the foundational components used across the entire project. These include configuration management, RAG retrieval, metrics factories, and utility functions.

## Module Structure

```
DeepEval_main_metrics/
├── config.py                   # Central configuration
├── retriever.py                # Vector store retriever
├── retrieval_context.py        # RAG chain (LCEL)
├── eval_dataset.py             # Dataset loader
├── metrics/                    # Core RAG metrics
│   ├── __init__.py
│   ├── factories.py           # Metric factories
│   ├── answer_relevancy.py
│   ├── faithfulness.py
│   ├── contextual_precision.py
│   ├── contextual_recall.py
│   └── contextual_relevancy.py
└── utils/                      # Utility functions
    └── safe_calculator.py     # Safe math evaluation
```

## Key Components

### 1. Configuration (`config.py`)

Central configuration management using environment variables.

**Classes:**

#### Paths
Manages all file and directory paths.

```python
from config import Paths

# Access paths
print(Paths.ROOT)                    # Project root
print(Paths.RAG_QUESTIONS_FILE)      # RAG questions JSON
print(Paths.VECTOR_STORE_PATH)       # FAISS vector store
print(Paths.MCP_SERVER_PATH)         # MCP server
print(Paths.LOGS_DIR)                # Logs directory
```

**Configuration via .env:**
```bash
RAG_QUESTIONS_FILE=rag_questions.json
VECTOR_STORE_PATH=/path/to/vector_store
MCP_SERVER_PATH=/path/to/mcp_server.py
```

#### LLMSettings
Settings for language model interactions.

```python
from config import LLMSettings

print(LLMSettings.DEFAULT_TEMPERATURE)  # 0.0 (deterministic)
print(LLMSettings.DEFAULT_MAX_TOKENS)   # 1000
```

**Configuration via .env:**
```bash
DEFAULT_TEMPERATURE=0
DEFAULT_MAX_TOKENS=1000
```

#### RetrieverSettings
Settings for document retrieval.

```python
from config import RetrieverSettings

print(RetrieverSettings.TOP_K)         # 2 documents
print(RetrieverSettings.SEARCH_TYPE)   # 'similarity'
```

**Configuration via .env:**
```bash
RETRIEVER_TOP_K=2
RETRIEVER_SEARCH_TYPE=similarity  # or mmr, similarity_score_threshold
```

#### APIKeys
Manages API keys for external services.

```python
from config import APIKeys

# Required
print(APIKeys.OPENAI_API_KEY)

# Optional
print(APIKeys.DEEPINFRA_API_KEY)
print(APIKeys.LANGSMITH_API_KEY)
```

**Configuration via .env:**
```bash
OPENAI_API_KEY=your-key
DEEPINFRA_API_KEY=your-key
LANGSMITH_API_KEY=your-key
```

### 2. Retriever (`retriever.py`)

FAISS vector store retriever for document retrieval.

**Features:**
- Loads pre-built FAISS vector store
- Configurable via `RetrieverSettings`
- Uses OpenAI embeddings
- Thread-safe singleton pattern

**Usage:**
```python
from retriever import retriever

# Retrieve documents
docs = retriever.invoke("What is machine learning?")

for doc in docs:
    print(doc.page_content)
    print(doc.metadata)
```

**Configuration:**
- Vector store path: `VECTOR_STORE_PATH` in .env
- Top-k documents: `RETRIEVER_TOP_K`
- Search type: `RETRIEVER_SEARCH_TYPE`

### 3. Retrieval Context (`retrieval_context.py`)

Modern RAG chain using LCEL (LangChain Expression Language).

**Features:**
- Compatible with LangChain 1.0+
- Composable pipeline architecture
- Streaming support
- Clear chain construction

**Functions:**

#### get_retrieval_context()
Main function for RAG question answering.

```python
from retrieval_context import get_retrieval_context

questions = ["What is ML?", "How does it work?"]
model_name = "deepseek-ai/DeepSeek-R1-0528"

answers, retrieved_data = get_retrieval_context(
    question=questions,
    model_name=model_name
)

# answers: ["Answer 1", "Answer 2"]
# retrieved_data: {"Question 1": ["context1", "context2"], ...}
```

**LCEL Chain Structure:**
```python
rag_chain = (
    {
        "context": lambda x: format_docs(retriever.invoke(x["question"])),
        "question": lambda x: x["question"]
    }
    | prompt
    | llm
    | StrOutputParser()
)
```

See [LANGCHAIN_1.0_MIGRATION.md](../../LANGCHAIN_1.0_MIGRATION.md) for migration details.

### 4. Evaluation Dataset (`eval_dataset.py`)

Loads and prepares test cases for RAG evaluation.

**Usage:**
```python
from eval_dataset import dataset

# Access test cases
for test_case in dataset.test_cases:
    print(test_case.input)              # Question
    print(test_case.actual_output)       # Model response
    print(test_case.expected_output)     # Reference answer
    print(test_case.retrieval_context)   # Retrieved docs
```

**Data Format:**
Loaded from `rag_questions.json`:
```json
{
	"Question 1": [
		["User question"],
		["Expected/reference answer"],
		["Actual model output"],
		["model-name-used"]
	]
}
```

### 5. Metrics (`metrics/`)

Core RAG evaluation metrics.

#### Metric Factories (`factories.py`)

Factory functions for creating metric instances.

```python
from metrics.factories import (
    create_answer_relevancy_metric,
    create_faithfulness_metric,
    create_contextual_precision_metric,
    create_contextual_recall_metric,
    create_contextual_relevancy_metric
)

# Create metrics with custom thresholds
answer_relevancy = create_answer_relevancy_metric(threshold=0.8)
faithfulness = create_faithfulness_metric(threshold=0.7)
```

#### Individual Metrics

Each metric is defined in its own file:

**answer_relevancy.py**
- Evaluates if answer addresses the question
- Default threshold: 0.7

**faithfulness.py**
- Checks if answer is grounded in context
- Detects hallucinations
- Default threshold: 0.7

**contextual_precision.py**
- Measures relevance of retrieved contexts
- Default threshold: 0.7

**contextual_recall.py**
- Checks if all needed info was retrieved
- Default threshold: 0.7

**contextual_relevancy.py**
- Overall context relevancy
- Default threshold: 0.7

**Usage:**
```python
from metrics.answer_relevancy import metric
from deepeval.test_case import LLMTestCase

test_case = LLMTestCase(
    input="What is ML?",
    actual_output="Machine learning is...",
    retrieval_context=["context1", "context2"]
)

metric.measure(test_case)
print(f"Score: {metric.score}")
print(f"Reason: {metric.reason}")
```

### 6. Utilities (`utils/`)

#### Safe Calculator (`safe_calculator.py`)

AST-based safe mathematical expression evaluation.

**Features:**
- Prevents code injection
- Supports basic math operations
- Handles errors gracefully

```python
from utils.safe_calculator import safe_calculate

result = safe_calculate("2 + 2 * 5")  # "Result: 12"
result = safe_calculate("sqrt(16)")    # "Result: 4.0"
result = safe_calculate("eval('bad')")  # "Error: Invalid expression"
```

**Supported Operations:**
- Arithmetic: `+`, `-`, `*`, `/`, `**`, `//`, `%`
- Functions: `sqrt`, `abs`, `pow`
- Constants: numbers only

## Configuration Best Practices

### 1. Use .env for all config

Never hardcode paths or API keys:

```python
# Bad
VECTOR_STORE_PATH = "/home/user/data/store"

# Good
VECTOR_STORE_PATH = Path(os.getenv('VECTOR_STORE_PATH', './data/vector_store'))
```

### 2. Provide sensible defaults

```python
TOP_K = int(os.getenv('RETRIEVER_TOP_K', '2'))  # Default: 2
```

### 3. Document all config options

See `.env.example` for all available options.

### 4. Validate config on startup

```python
if not APIKeys.OPENAI_API_KEY:
    raise ValueError("OPENAI_API_KEY must be set")
```

## Environment Variables Reference

| Variable | Required | Default | Description |
|----------|----------|---------|-------------|
| `OPENAI_API_KEY` | ✅ Yes | - | OpenAI API key |
| `DEEPINFRA_API_KEY` | ❌ No | - | DeepInfra API key |
| `LANGSMITH_API_KEY` | ❌ No | - | LangSmith API key |
| `VECTOR_STORE_PATH` | ✅ Yes | `./data/vector_store` | FAISS store path |
| `RAG_QUESTIONS_FILE` | ❌ No | `rag_questions.json` | Questions file |
| `DEFAULT_TEMPERATURE` | ❌ No | `0` | LLM temperature |
| `DEFAULT_MAX_TOKENS` | ❌ No | `1000` | Max response tokens |
| `RETRIEVER_TOP_K` | ❌ No | `2` | Docs to retrieve |
| `RETRIEVER_SEARCH_TYPE` | ❌ No | `similarity` | Search algorithm |
| `MCP_SERVER_PATH` | ❌ No | `./mcp_tests/mcp_server_fixed.py` | MCP server path |

## Troubleshooting

### Issue: Config not loading

**Solution**: Ensure `.env` file exists in project root

```bash
ls -la .env
# If not exists, copy from example
cp .env.example .env
```

### Issue: Vector store not found

**Solution**: Check path and ensure it exists

```python
from config import Paths
print(Paths.VECTOR_STORE_PATH.exists())  # Should be True
```

### Issue: API key errors

**Solution**: Verify key is set in .env

```bash
grep OPENAI_API_KEY .env
```

## Testing Core Modules

Test configuration:
```python
python -c "from config import Paths, APIKeys; print('Config OK')"
```

Test retriever:
```python
python -c "from retriever import retriever; print(retriever.invoke('test'))"
```

Test RAG chain:
```python
python -c "from retrieval_context import get_retrieval_context; print('RAG OK')"
```

## Related Documentation

- [MCP Tests](../mcp_tests/README.md)
- [Agentic Module](../agentic/README.md)
- [RAG Metrics](../rag_metrics/README.md)
- [Others Tests](../others/README.md)
- [Setup Guide](../../SETUP.md)
