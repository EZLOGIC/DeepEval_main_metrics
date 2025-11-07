# RAG Metrics Module

## Overview

The **RAG Metrics** module provides comprehensive evaluation of Retrieval-Augmented Generation (RAG) systems using DeepEval's specialized metrics. It includes test suites for answer quality, context relevance, and faithfulness.

## Purpose

This module enables:
- Evaluating RAG system performance
- Testing answer relevancy and faithfulness
- Measuring context precision and recall
- Assessing contextual relevancy
- Running automated test suites with pytest

## Module Structure

```
rag_metrics/
├── test_answer_relevancy.py      # Answer relevancy tests
├── test_faithfulness.py           # Faithfulness tests
├── test_contextual_precision.py   # Context precision tests
├── test_contextual_recall.py      # Context recall tests
├── test_contextual_relevancy.py   # Context relevancy tests
├── eval_dataset.py                # Dataset loader
└── IMPORT_FIX.md                  # Import troubleshooting guide
```

## Key Components

### 1. Test Files

Each test file evaluates a specific aspect of RAG performance.

#### Answer Relevancy (`test_answer_relevancy.py`)

Evaluates how relevant generated answers are to input questions.

**Measures:**
- Answer addresses the question
- Response is on-topic
- No irrelevant information

**Usage:**
```bash
deepeval test run rag_metrics/test_answer_relevancy.py
```

#### Faithfulness (`test_faithfulness.py`)

Checks if answers are faithful to provided context.

**Measures:**
- No hallucinations
- Claims supported by context
- No contradictions

**Usage:**
```bash
deepeval test run rag_metrics/test_faithfulness.py
```

#### Contextual Precision (`test_contextual_precision.py`)

Evaluates precision of retrieved context.

**Measures:**
- Retrieved contexts are relevant
- Minimal irrelevant information
- High signal-to-noise ratio

**Usage:**
```bash
deepeval test run rag_metrics/test_contextual_precision.py
```

#### Contextual Recall (`test_contextual_recall.py`)

Evaluates recall of retrieved context.

**Measures:**
- All relevant info retrieved
- Nothing important missing
- Comprehensive coverage

**Usage:**
```bash
deepeval test run rag_metrics/test_contextual_recall.py
```

#### Contextual Relevancy (`test_contextual_relevancy.py`)

Evaluates overall relevancy of retrieved context.

**Measures:**
- Context matches query intent
- Information is pertinent
- No off-topic content

**Usage:**
```bash
deepeval test run rag_metrics/test_contextual_relevancy.py
```

### 2. Evaluation Dataset (`eval_dataset.py`)

Loads and prepares test cases from RAG questions file.

**Structure:**
```python
dataset = EvaluationDataset(
    questions_file="rag_questions.json",
    model_name="deepseek-ai/DeepSeek-R1-0528"
)

for test_case in dataset.test_cases:
    # test_case.input - User question
    # test_case.actual_output - Model response
    # test_case.expected_output - Reference answer
    # test_case.retrieval_context - Retrieved documents
```

## RAG Questions Format

The module expects `rag_questions.json` in this format:

```json
{
	"Question 1": [
		["What is machine learning?"],
		["Expected/reference answer or context"],
		["Actual model output"],
		["model-name-used"]
	],
	"Question 2": [
		["Another question"],
		["Reference answer"],
		["Model output"],
		["model-name"]
	]
}
```

See `rag_questions.json.example` for detailed format.

## Running Tests

### Run All RAG Tests

```bash
deepeval test run rag_metrics/
```

### Run Specific Metric

```bash
# Answer relevancy
deepeval test run rag_metrics/test_answer_relevancy.py

# Faithfulness
deepeval test run rag_metrics/test_faithfulness.py

# Contextual metrics
deepeval test run rag_metrics/test_contextual_precision.py
deepeval test run rag_metrics/test_contextual_recall.py
deepeval test run rag_metrics/test_contextual_relevancy.py
```

### Run with Verbose Output

```bash
deepeval test run rag_metrics/test_faithfulness.py -v
```

### Run Specific Test Case

```bash
deepeval test run rag_metrics/test_answer_relevancy.py::test_answer_relevancy[test_case0]
```

## Configuration

### Required Setup

1. **Create RAG questions file:**
```bash
cp rag_questions.json.example rag_questions.json
# Edit with your questions
```

2. **Set environment variables:**
```bash
# In .env file
OPENAI_API_KEY=your-key
RAG_QUESTIONS_FILE=rag_questions.json
```

3. **Ensure vector store exists:**
```bash
# Set in .env
VECTOR_STORE_PATH=/path/to/your/vector_store
```

## Metrics Thresholds

Each metric has a configurable threshold (default 0.7):

```python
# In individual test files
from metrics.answer_relevancy import metric

# metric.threshold = 0.7 (default)
```

To change thresholds, edit the metric factory files in `metrics/`.

## Test Output

Each test provides detailed output:

```
test_answer_relevancy[test_case0] PASSED
  Metric: AnswerRelevancyMetric
  Score: 0.85
  Threshold: 0.70
  Status: PASS
  Reason: The answer directly addresses the question...
```

## Understanding Metrics

### Answer Relevancy
- **High score**: Answer is on-topic and addresses question
- **Low score**: Answer is off-topic or doesn't address question

### Faithfulness
- **High score**: Answer is grounded in context, no hallucinations
- **Low score**: Answer contains unsupported claims or contradictions

### Contextual Precision
- **High score**: Retrieved contexts are highly relevant
- **Low score**: Many irrelevant contexts retrieved

### Contextual Recall
- **High score**: All needed information was retrieved
- **Low score**: Important information is missing

### Contextual Relevancy
- **High score**: Context matches query intent well
- **Low score**: Context is off-topic or irrelevant

## Integration with RAG System

The tests use the modern LCEL (LangChain Expression Language) approach:

```python
# From retrieval_context.py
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

This is compatible with LangChain 1.0+. See [LANGCHAIN_1.0_MIGRATION.md](../../LANGCHAIN_1.0_MIGRATION.md) for details.

## Troubleshooting

### Issue: ModuleNotFoundError

**Solution**: Ensure you're in project root and virtual environment is activated

```bash
cd DeepEval_main_metrics
source venv/bin/activate  # or .\venv\Scripts\activate on Windows
pytest rag_metrics/ -v
```

### Issue: Vector store not found

**Solution**: Check `VECTOR_STORE_PATH` in `.env` points to correct directory

### Issue: No test cases generated

**Solution**: Ensure `rag_questions.json` exists and has correct format

### Issue: Import errors with LangChain

**Solution**: See [IMPORT_FIX.md](../../rag_metrics/IMPORT_FIX.md) for solutions

## Best Practices

1. **Use representative questions**: Cover various query types
2. **Provide reference answers**: Helps metrics evaluate correctly
3. **Test regularly**: Run after RAG system changes
4. **Track metrics over time**: Monitor improvements
5. **Combine metrics**: Use all five for comprehensive evaluation

## Custom Test Cases

Add your own test cases to `rag_questions.json`:

```json
{
	"My Custom Test": [
		["Your question here"],
		["Expected/reference answer"],
		["Leave empty - will be generated by RAG"],
		["your-model-name"]
	]
}
```

Then run:

```bash
python eval_dataset.py  # Generate responses
deepeval test run rag_metrics/  # Run tests
```

## Interpreting Results

### All Tests Pass
✅ Your RAG system is performing well across all dimensions

### Faithfulness Fails
⚠️ System may be hallucinating - check context quality

### Contextual Precision/Recall Fails
⚠️ Retrieval system needs improvement - check embeddings/retriever

### Answer Relevancy Fails
⚠️ LLM responses may be off-topic - check prompts

## API Reference

Metrics are defined in `metrics/` directory:
- [answer_relevancy.py](../../metrics/answer_relevancy.py)
- [faithfulness.py](../../metrics/faithfulness.py)
- [contextual_precision.py](../../metrics/contextual_precision.py)
- [contextual_recall.py](../../metrics/contextual_recall.py)
- [contextual_relevancy.py](../../metrics/contextual_relevancy.py)

## Related Documentation

- [Core Modules](../core/README.md)
- [MCP Tests](../mcp_tests/README.md)
- [Agentic Module](../agentic/README.md)
- [LangChain Migration Guide](../../LANGCHAIN_1.0_MIGRATION.md)

## Further Reading

- [DeepEval RAG Metrics](https://docs.deepeval.com/docs/metrics-rag)
- [LangChain RAG Tutorial](https://python.langchain.com/docs/tutorials/rag/)
- [RAGAS Metrics](https://docs.ragas.io/en/latest/concepts/metrics/)
