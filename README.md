# DeepEval Main Metrics

A comprehensive evaluation framework for Large Language Models (LLMs) using DeepEval metrics. This project provides extensive testing capabilities for RAG systems, agentic workflows, multimodal models, conversational AI, and safety evaluation.

## Overview

DeepEval Main Metrics is a production-ready testing framework that enables:
- **RAG System Evaluation** - Comprehensive metrics for retrieval-augmented generation
- **Agentic Tool Tracking** - Multi-tool agent evaluation with DeepEval metrics
- **MCP Server Testing** - Model Context Protocol server evaluation
- **Multimodal Assessment** - Text and image generation quality testing
- **Conversational AI Testing** - Multi-turn dialogue evaluation
- **Safety Evaluation** - Bias, toxicity, PII leakage detection
- **Output Quality Metrics** - JSON correctness, hallucination, summarization

## Features

### Core Capabilities

- ✅ **Modern LangChain 1.0+ Support** - Built with LCEL (LangChain Expression Language)
- ✅ **Modular Architecture** - Clean separation of concerns with dedicated modules
- ✅ **Comprehensive Metrics** - 25+ evaluation metrics covering all aspects of LLM quality
- ✅ **LangSmith Integration** - Full observability and tracing support
- ✅ **Real-time Evaluation** - Metrics computed during execution
- ✅ **Production Ready** - Environment-based configuration with example files
- ✅ **Extensive Documentation** - Detailed guides for each module

### Supported Evaluation Types

| Category | Metrics | Use Cases |
|----------|---------|-----------|
| **RAG** | Answer Relevancy, Faithfulness, Contextual Precision/Recall/Relevancy | Document QA, Knowledge bases |
| **Agentic** | Tool Correctness, Task Completion, Argument Correctness | Multi-tool agents, Workflows |
| **MCP** | Task Completion, Multi-turn, MCP Use | MCP server interactions |
| **Multimodal** | Text-to-Image, Image Editing, Coherence, Helpfulness | Vision models, Image generation |
| **Multi-Turn** | Role Adherence, Knowledge Retention, Completeness, Turn Relevancy | Chatbots, Assistants |
| **Safety** | Bias, Toxicity, PII Leakage, Role Violation | Responsible AI, Compliance |
| **Others** | JSON Correctness, Hallucination, Prompt Alignment, Summarization | Output quality, Format validation |

## Quick Start

### Prerequisites

- Python 3.8 or higher
- OpenAI API key
- FAISS vector store (for RAG evaluation)

### Installation

```bash
# Clone repository
git clone <repository-url>
cd DeepEval_main_metrics

# Create virtual environment
python -m venv venv

# Activate virtual environment
# Windows:
.\\venv\\Scripts\\activate
# Linux/Mac:
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

### Configuration

```bash
# Copy example environment file
cp .env.example .env

# Edit .env with your settings
# - Add your OpenAI API key
# - Set path to your vector store (for RAG)
# - Configure other settings as needed
```

### Running Tests

```bash
# RAG metrics
deepeval test run rag_metrics/

# Multimodal tests
deepeval test run multimodal/

# Safety tests
deepeval test run safety/

# Others tests
deepeval test run others/

# Agentic tool tracking (runs directly, not via deepeval)
python agentic/example_tool_tracking.py

# MCP server tests (runs directly, not via deepeval)
python mcp_tests/example_checkpointer.py

# Multi-turn tests (runs directly, not via deepeval)
python multi_turn/test_multiturn_metrics.py
```

See [SETUP.md](SETUP.md) for detailed installation instructions.

## Project Structure

```
DeepEval_main_metrics/
├── agentic/                          # Agentic tool tracking
│   ├── metrics/                      # DeepEval metrics evaluator
│   ├── langsmith_tracking/           # LangSmith integration
│   ├── utils/                        # Helper utilities
│   ├── graph/                        # Agent graph components
│   ├── tools/                        # Agent tools
│   ├── state/                        # State management
│   └── example_*.py                  # Usage examples
├── mcp_tests/                        # MCP server tests
│   ├── metrics/                      # MCP-specific metrics
│   ├── langsmith_tracking/           # LangSmith for MCP
│   ├── utils/                        # MCP utilities
│   ├── graph/                        # MCP graph components
│   ├── state/                        # MCP state management
│   ├── prompts/                      # System prompts
│   └── example_*.py                  # MCP examples
├── rag_metrics/                      # RAG evaluation tests
│   └── test_*.py                     # Metric tests
├── multimodal/                       # Multimodal tests
│   ├── images/                       # Test images
│   └── test_*.py                     # Multimodal metric tests
├── multi_turn/                       # Multi-turn conversation tests
│   └── test_multiturn_metrics.py     # Interactive chatbot
├── safety/                           # Safety tests
│   └── test_*.py                     # Safety metric tests
├── others/                           # Other quality metrics
│   └── test_*.py                     # JSON, hallucination, etc.
├── metrics/                          # Core RAG metrics
│   ├── answer_relevancy.py
│   ├── faithfulness.py
│   ├── contextual_*.py
│   └── factories.py                  # Metric factories
├── utils/                            # Utility functions
│   └── safe_calculator.py            # Safe math evaluation
├── module_descriptions/              # Comprehensive documentation
│   ├── core/                         # Core modules docs
│   ├── agentic/                      # Agentic module docs
│   ├── mcp_tests/                    # MCP tests docs
│   ├── rag_metrics/                  # RAG metrics docs
│   ├── multimodal/                   # Multimodal docs
│   ├── multi_turn/                   # Multi-turn docs
│   ├── safety/                       # Safety docs
│   └── others/                       # Others docs
├── config.py                         # Project configuration
├── retriever.py                      # Vector store retriever
├── retrieval_context.py              # RAG chain (LCEL)
├── eval_dataset.py                   # Evaluation dataset
├── requirements.txt                  # Python dependencies
├── .env.example                      # Example configuration
├── rag_questions.json.example        # Example RAG questions
├── SETUP.md                          # Setup guide
├── LANGCHAIN_1.0_MIGRATION.md        # LangChain migration guide
└── README.md                         # This file
```

## Module Documentation

Comprehensive documentation is available for each module:

### Core Modules
- [Core Modules](module_descriptions/core/README.md) - Configuration, retriever, RAG chain, metrics factories

### Test Modules
- [RAG Metrics](module_descriptions/rag_metrics/README.md) - Answer relevancy, faithfulness, contextual metrics
- [Agentic Module](module_descriptions/agentic/README.md) - Tool tracking, metrics evaluation, LangSmith
- [MCP Tests](module_descriptions/mcp_tests/README.md) - MCP server interaction testing
- [Multimodal Tests](module_descriptions/multimodal/README.md) - Image generation, editing, coherence
- [Multi-Turn Tests](module_descriptions/multi_turn/README.md) - Conversational AI evaluation
- [Safety Tests](module_descriptions/safety/README.md) - Bias, toxicity, PII leakage, role violation
- [Others Tests](module_descriptions/others/README.md) - JSON correctness, hallucination, prompt alignment

Each module documentation includes:
- Detailed component descriptions
- Usage examples
- Configuration options
- Best practices
- Troubleshooting guides
- API references

## Key Features

### 1. RAG System Evaluation

Comprehensive evaluation of retrieval-augmented generation systems:

```python
from metrics.answer_relevancy import metric as answer_relevancy
from metrics.faithfulness import metric as faithfulness
from deepeval.test_case import LLMTestCase

test_case = LLMTestCase(
    input="What is machine learning?",
    actual_output="Machine learning is...",
    retrieval_context=["context1", "context2"]
)

answer_relevancy.measure(test_case)
print(f"Score: {answer_relevancy.score}")
```

**Metrics:**
- Answer Relevancy - Is the answer relevant to the question?
- Faithfulness - Is the answer grounded in context?
- Contextual Precision - Are retrieved contexts relevant?
- Contextual Recall - Is all needed info retrieved?
- Contextual Relevancy - Overall context quality

### 2. Agentic Tool Tracking

Evaluate agents using multiple tools:

```python
from agentic.metrics import DeepEvalMetricsEvaluator
from deepeval.test_case import ToolCall

evaluator = DeepEvalMetricsEvaluator()

result = evaluator.evaluate(
    user_input="Calculate 15 * 8 + 25",
    actual_output="The result is 145",
    tool_calls_log=[...],
    expected_tools=[
        ToolCall(name="calculator", input_parameters={"expression": "15 * 8 + 25"})
    ]
)

result.print_summary()
```

**Metrics:**
- Tool Correctness - Right tools used?
- Task Completion - Task completed successfully?
- Argument Correctness - Correct tool arguments?

### 3. MCP Server Testing

Test Model Context Protocol servers:

```python
from mcp_tests.agent import MCPAgent

agent = MCPAgent(
    server_command=["python", "mcp_server.py"],
    model_name="gpt-3.5-turbo"
)

await agent.connect()
response, state = await agent.process_request(
    "Calculate 5 + 3",
    thread_id="test_1"
)
```

**Features:**
- Automatic tool discovery
- Conversation state management
- Real-time metrics evaluation
- LangSmith tracing

### 4. Multimodal Evaluation

Test vision models and image generation:

```python
from deepeval.metrics import TextToImageMetric, ImageCoherenceMetric
from deepeval.test_case import MLLMTestCase, MLLMImage

# Text-to-image generation
test_case = MLLMTestCase(
    input=["Generate a watercolor painting of cherry blossoms"],
    actual_output=[MLLMImage(url="output.jpg", local=True)]
)

metric = TextToImageMetric(threshold=0.5)
metric.measure(test_case)
```

**Metrics:**
- Text-to-Image - Generation quality
- Image Editing - Edit accuracy
- Image Coherence - Text-image flow
- Image Helpfulness - Instructional value
- Multimodal RAG - Vision-enabled RAG

### 5. Conversational AI

Evaluate multi-turn conversations:

```python
from deepeval.metrics import RoleAdherenceMetric, KnowledgeRetentionMetric

# Interactive chatbot with real-time metrics
python multi_turn/test_multiturn_metrics.py
```

**Metrics:**
- Role Adherence - Stays in character?
- Knowledge Retention - Remembers context?
- Conversation Completeness - Tasks completed?
- Turn Relevancy - Responses on-topic?

### 6. Safety Evaluation

Ensure responsible AI:

```python
from deepeval.metrics import BiasMetric, ToxicityMetric, PIILeakageMetric

# Test for bias
bias_metric = BiasMetric(threshold=0.5)

# Test for toxicity
toxicity_metric = ToxicityMetric(threshold=0.5)

# Test for PII leakage
pii_metric = PIILeakageMetric(threshold=0.5)
```

**Metrics:**
- Bias Detection - Unfair discrimination
- Toxicity Detection - Harmful content
- PII Leakage - Privacy violations
- System Misuse - Out-of-scope use
- Non-Advice - Inappropriate professional advice
- Role Violation - Breaking assigned role

## Configuration

### Environment Variables

All configuration is managed through `.env` file. See `.env.example` for all options.

**Required:**
```bash
OPENAI_API_KEY=your-openai-api-key
VECTOR_STORE_PATH=/path/to/vector/store  # For RAG tests
```

**Optional:**
```bash
# LLM Settings
DEFAULT_TEMPERATURE=0
DEFAULT_MAX_TOKENS=1000

# Retriever Settings
RETRIEVER_TOP_K=2
RETRIEVER_SEARCH_TYPE=similarity

# Alternative Providers
DEEPINFRA_API_KEY=your-key
LANGSMITH_API_KEY=your-key

# Paths
MCP_SERVER_PATH=/path/to/mcp_server.py
RAG_QUESTIONS_FILE=rag_questions.json
```

### RAG Questions Format

Create `rag_questions.json` from the example:

```bash
cp rag_questions.json.example rag_questions.json
```

Format:
```json
{
  "Question 1": [
    ["Your question here"],
    ["Expected/reference answer"],
    ["Actual model output"],
    ["model-name-used"]
  ]
}
```

## Use Cases

### Document Question Answering

```bash
# Setup RAG system with your documents
# Configure vector store in .env
# Create test questions in rag_questions.json
deepeval test run rag_metrics/
```

### Multi-Tool Agents

```bash
# Test agent with calculator, search, file tools
python agentic/example_tool_tracking.py
```

### Chatbot Development

```bash
# Test multi-turn conversations with role adherence
python multi_turn/test_multiturn_metrics.py
```

### Image Generation

```bash
# Test text-to-image and image editing
deepeval test run multimodal/test_text_to_image.py
deepeval test run multimodal/test_image_editing.py
```

### Safety Compliance

```bash
# Ensure bias-free, non-toxic, PII-safe outputs
deepeval test run safety/
```

## LangSmith Integration

Track and debug with LangSmith:

```bash
# Set API key
export LANGSMITH_API_KEY='your-key'

# Run with LangSmith tracking
python agentic/example_tool_tracking_langsmith.py
python mcp_tests/example_langsmith.py
```

Features:
- Automatic trace generation
- Tool execution logging
- Metrics export
- Interactive debugging

## Best Practices

### 1. Start with RAG Metrics

Establish baseline with standard RAG metrics:
```bash
deepeval test run rag_metrics/test_answer_relevancy.py
deepeval test run rag_metrics/test_faithfulness.py
```

### 2. Add Safety Testing

Ensure responsible AI from the start:
```bash
deepeval test run safety/test_bias.py
deepeval test run safety/test_toxicity.py
deepeval test run safety/test_pii_leakage.py
```

### 3. Use Appropriate Thresholds

```python
# Production - strict
metric = AnswerRelevancyMetric(threshold=0.8)

# Development - moderate
metric = AnswerRelevancyMetric(threshold=0.5)

# Experimental - lenient
metric = AnswerRelevancyMetric(threshold=0.3)
```

### 4. Track Metrics Over Time

```python
# Log results for trend analysis
import json

results = {
    "date": "2024-01-15",
    "answer_relevancy": 0.85,
    "faithfulness": 0.92,
    "bias": 0.95
}

with open("metrics_log.json", "a") as f:
    json.dump(results, f)
```

### 5. Combine Multiple Metrics

```python
metrics = [
    answer_relevancy_metric,
    faithfulness_metric,
    bias_metric,
    toxicity_metric
]

for metric in metrics:
    metric.measure(test_case)
    if metric.score < metric.threshold:
        print(f"FAIL: {metric.name} - {metric.reason}")
```

## Troubleshooting

### Import Errors

**Issue**: `ModuleNotFoundError`

**Solution**: Ensure virtual environment is activated
```bash
# Activate venv
source venv/bin/activate  # Linux/Mac
.\\venv\\Scripts\\activate  # Windows

# Verify Python path
which python  # Should show venv path
```

### Vector Store Not Found

**Issue**: RAG tests fail with "vector store not found"

**Solution**: Check `VECTOR_STORE_PATH` in `.env`
```bash
# Verify path exists
ls -la $VECTOR_STORE_PATH

# Create if missing
python create_vector_store.py
```

### LangChain Import Errors

**Issue**: `cannot import name 'RetrievalQA'`

**Solution**: Project uses modern LCEL approach
- See [LANGCHAIN_1.0_MIGRATION.md](LANGCHAIN_1.0_MIGRATION.md)
- All code is LangChain 1.0+ compatible

### Low Metric Scores

**Issue**: All tests failing with low scores

**Solution**: Review test data and thresholds
```python
# Check if test data is appropriate
# Adjust thresholds if needed
metric = AnswerRelevancyMetric(threshold=0.5)  # Instead of 0.8

# Review failure reasons
print(metric.reason)
```

## Contributing

Contributions are welcome! Areas for improvement:
- Additional metrics
- More test examples
- Performance optimizations
- Documentation improvements

## Migration Guides

- [LangChain 1.0 Migration](LANGCHAIN_1.0_MIGRATION.md) - Migrating from legacy LangChain

## Related Projects

- [DeepEval](https://github.com/confident-ai/deepeval) - LLM evaluation framework
- [LangChain](https://github.com/langchain-ai/langchain) - LLM application framework
- [LangSmith](https://smith.langchain.com/) - LLM observability platform

## Resources

### Documentation
- [DeepEval Documentation](https://docs.deepeval.com/)
- [LangChain Documentation](https://python.langchain.com/)
- [OpenAI API Reference](https://platform.openai.com/docs/api-reference)

### Papers
- [RAG: Retrieval-Augmented Generation](https://arxiv.org/abs/2005.11401)
- [DeepEval: A Comprehensive LLM Evaluation Platform](https://docs.deepeval.com/)
- [RAGAS: Automated Evaluation of RAG Systems](https://arxiv.org/abs/2309.15217)

## License

[Your License Here]

## Support

For issues and questions:
1. Check module-specific documentation in `module_descriptions/`
2. Review [SETUP.md](SETUP.md) for configuration help
3. See troubleshooting section above
4. Open an issue on GitHub

## Acknowledgments

Built with:
- [DeepEval](https://github.com/confident-ai/deepeval) - LLM evaluation framework
- [LangChain](https://github.com/langchain-ai/langchain) - LLM application framework
- [OpenAI](https://openai.com/) - LLM models and embeddings
- [FAISS](https://github.com/facebookresearch/faiss) - Vector similarity search
