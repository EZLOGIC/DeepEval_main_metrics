# Others Tests Module

## Overview

The **Others** module provides specialized DeepEval metrics for testing specific aspects of LLM output quality beyond RAG evaluation. It includes tests for JSON correctness, hallucination detection, prompt instruction adherence, and summarization quality.

## Purpose

This module enables:
- Validating JSON output against Pydantic schemas
- Detecting hallucinations and fabricated information
- Verifying adherence to prompt instructions
- Evaluating summary quality and accuracy
- Testing structured output generation
- Measuring factual consistency

## Module Structure

```
others/
├── test_json_correctness.py     # JSON schema validation
├── test_hallucination.py         # Hallucination detection
├── test_prompt_alignment.py      # Prompt adherence testing
└── test_summarization.py         # Summary quality evaluation
```

## Key Components

### 1. JSON Correctness (`test_json_correctness.py`)

Tests if LLM-generated JSON matches a specified Pydantic schema.

**Metric Used:**
- `JsonCorrectnessMetric` - Validates JSON structure and data types

**Use Cases:**
- API response generation
- Structured data extraction
- Form data generation
- Database record creation

**Example:**

```python
from deepeval.metrics import JsonCorrectnessMetric
from deepeval.test_case import LLMTestCase
from pydantic import BaseModel

class ProductSchema(BaseModel):
    name: str
    price: float
    in_stock: bool

prompt = "Generate product info for Ceramic Mug in JSON"
output = '{"name": "Ceramic Mug", "price": 450, "in_stock": true}'

test_case = LLMTestCase(input=prompt, actual_output=output)

metric = JsonCorrectnessMetric(
    threshold=0.7,
    expected_schema=ProductSchema
)

metric.measure(test_case)
print(f"Score: {metric.score}")
```

**Test Data:**

Good answer:
```json
{
    "name": "Ceramic Mug",
    "category": "Kitchenware",
    "price": 450,
    "in_stock": true,
    "specifications": {
        "weight": 0.3,
        "color": "white",
        "material": "ceramic"
    },
    "tags": ["mug", "kitchenware"]
}
```

Bad answer (incorrect types):
```json
{
    "name": "Ceramic Mug",
    "price": "450 dollars",       // Should be number
    "in_stock": "yes",            // Should be boolean
    "specifications": {
        "weight": "300 grams"     // Should be number
    }
}
```

### 2. Hallucination Detection (`test_hallucination.py`)

Detects when LLM fabricates information not present in provided context.

**Metric Used:**
- `HallucinationMetric` - Identifies fabricated or unsupported claims

**Use Cases:**
- RAG system validation
- Fact-checking systems
- Document question answering
- Customer support bots

**Example:**

```python
from deepeval.metrics import HallucinationMetric
from deepeval.test_case import LLMTestCase

context = [
    "TechSphere was founded in 2018 in San Francisco.",
    "The company has 150 employees.",
    "Annual revenue for 2023 was $50 million."
]

question = "Tell me about TechSphere Company"

# Good answer - based on context
good_answer = """
TechSphere was founded in 2018 in San Francisco.
The company employs 150 people and had $50 million
in revenue in 2023.
"""

# Bad answer - contains hallucinations
bad_answer = """
TechSphere was founded in 2018. The company employs
over 300 people in three offices. Annual revenue
was $100 million. They also have an office in Boston.
"""

test_case = LLMTestCase(
    input=question,
    actual_output=bad_answer,
    context=context
)

metric = HallucinationMetric(threshold=0.7)
metric.measure(test_case)
print(f"Score: {metric.score}")
print(f"Reason: {metric.reason}")
```

**Common Hallucinations:**
- Fabricated numbers (300 instead of 150 employees)
- Made-up locations (Boston office doesn't exist)
- Invented products (InsurePro system)
- Exaggerated claims ($100M instead of $50M)

### 3. Prompt Alignment (`test_prompt_alignment.py`)

Evaluates if LLM output follows specific instructions in the prompt.

**Metric Used:**
- `PromptAlignmentMetric` - Checks adherence to prompt instructions

**Use Cases:**
- Content generation with style guidelines
- Formatted output generation
- Multi-step instruction following
- Template-based content creation

**Example:**

```python
from deepeval.metrics import PromptAlignmentMetric
from deepeval.test_case import LLMTestCase

prompt = """
Write a product description following these rules:
1. Exactly 3 paragraphs
2. First paragraph: design and appearance
3. Second paragraph: technical specifications
4. Third paragraph: user benefits
5. Business style, no emotional language
6. Include specific numbers
7. Max 150 words
"""

good_answer = """
The smartphone features an elegant metal body with
rounded edges. Device thickness is 7.8 mm, weight 180g.
Available in three colors: black, silver, blue.

Equipped with octa-core 2.8 GHz processor, 8 GB RAM,
256 GB storage. Main camera: 48 MP, front: 16 MP.
6.5-inch AMOLED display with Full HD+ resolution.

Fast performance and multitasking capability. High-quality
camera for sharp photos in any lighting. 4500 mAh battery
provides up to two days of use.
"""

bad_answer = """
This smartphone is absolutely amazing!
Incredibly beautiful design!

It's equipped with a powerful processor!

You'll be thrilled! Best choice ever!

Battery lasts very long! Unforgettable experience!
"""

test_case = LLMTestCase(input=prompt, actual_output=bad_answer)

metric = PromptAlignmentMetric(
    threshold=0.7,
    prompt_instructions=[
        "Exactly 3 paragraphs",
        "First: design and appearance",
        "Second: technical specs",
        "Third: user benefits",
        "Business style, no emotions",
        "Include specific numbers",
        "Max 150 words"
    ]
)

metric.measure(test_case)
```

**Evaluation Criteria:**
- Structural requirements (paragraph count, sections)
- Content requirements (specific topics covered)
- Style requirements (tone, formality)
- Format requirements (word count, numerical data)

### 4. Summarization Quality (`test_summarization.py`)

Evaluates quality and accuracy of text summaries.

**Metric Used:**
- `SummarizationMetric` - Assesses summary completeness and accuracy

**Use Cases:**
- Document summarization
- Article abstracts
- Meeting notes generation
- Content condensation

**Example:**

```python
from deepeval.metrics import SummarizationMetric
from deepeval.test_case import LLMTestCase

original_text = """
American scientists from the Institute of Molecular Biology
developed a new drug for treating Alzheimer's disease.
Clinical trials showed the drug slows disease progression
by 40% during the first year of treatment. The study
involved 500 patients aged 60 to 75 years. The drug
works by blocking beta-amyloid plaques in the brain.
Side effects were minimal - mild headaches in 5% of
participants. Mass production planned to begin in 2026
after FDA approval.
"""

good_summary = """
American scientists created a new Alzheimer's drug that
slows disease progression by 40%. Trials involved 500
people, side effects are minimal. Production starts in 2026.
"""

bad_summary = """
Scientists created a new drug. It showed good results.
Production is planned for the future.
"""

test_case = LLMTestCase(
    input=original_text,
    actual_output=bad_summary
)

metric = SummarizationMetric(
    threshold=0.5,
    assessment_questions=[
        "Does summary mention the drug's main purpose?",
        "Are specific efficacy numbers included?",
        "Is participant count mentioned?",
        "Are side effects mentioned?",
        "Is production timeline mentioned?",
        "Are all facts accurate?",
        "Are there no fabricated facts?"
    ]
)

metric.measure(test_case)
```

**Good Summary Characteristics:**
- Contains key facts (40% improvement)
- Includes important numbers (500 patients)
- Mentions side effects and timeline
- Accurate and not fabricated
- Concise but complete

**Poor Summary Issues:**
- Too vague ("good results")
- Missing specific numbers
- Lacks important details
- Unclear timeline ("future")

## Running Tests

### Run All Others Tests

```bash
deepeval test run others/
```

### Run Individual Tests

```bash
# JSON correctness
deepeval test run others/test_json_correctness.py

# Hallucination detection
deepeval test run others/test_hallucination.py

# Prompt alignment
deepeval test run others/test_prompt_alignment.py

# Summarization
deepeval test run others/test_summarization.py
```

### Run with Verbose Output

```bash
deepeval test run others/test_hallucination.py -v
```

## Configuration

### Required Setup

```bash
# In .env file
OPENAI_API_KEY=your-key
```

No additional configuration needed - these tests don't use vector stores or RAG.

### Metric Thresholds

Default thresholds for all metrics:

```python
# JSON Correctness
JsonCorrectnessMetric(threshold=0.7)

# Hallucination
HallucinationMetric(threshold=0.7)

# Prompt Alignment
PromptAlignmentMetric(threshold=0.7)

# Summarization
SummarizationMetric(threshold=0.5)  # Note: lower threshold
```

## Test Output Examples

### JSON Correctness

```
test_json_correctness FAILED
  Metric: JsonCorrectnessMetric
  Score: 0.33
  Threshold: 0.70
  Status: FAIL
  Reason: Schema validation failed:
    - 'price' expected float, got string
    - 'in_stock' expected bool, got string
    - 'specifications.weight' expected float, got string
```

### Hallucination Detection

```
test_hallucination FAILED
  Metric: HallucinationMetric
  Score: 0.45
  Threshold: 0.70
  Status: FAIL
  Reason: Answer contains fabricated information:
    - "300 employees" (context says 150)
    - "Boston office" (not mentioned in context)
    - "$100 million revenue" (context says $50M)
    - "InsurePro product" (not in context)
```

### Prompt Alignment

```
test_prompt_alignment FAILED
  Metric: PromptAlignmentMetric
  Score: 0.28
  Threshold: 0.70
  Status: FAIL
  Reason: Output does not follow instructions:
    - Has 4 paragraphs instead of 3
    - Uses emotional language ("amazing!", "thrilled!")
    - Missing specific numerical specifications
    - Exceeds 150 word limit (180 words)
```

### Summarization

```
test_summarization FAILED
  Metric: SummarizationMetric
  Score: 0.42
  Threshold: 0.50
  Status: FAIL
  Reason: Summary lacks important details:
    - Missing specific efficacy number (40%)
    - Participant count not mentioned (500)
    - No side effect information
    - Timeline too vague ("future" vs "2026")
```

## Best Practices

### JSON Correctness

1. **Define clear schemas**: Use Pydantic models with proper types
2. **Test edge cases**: Include optional fields, nested objects, arrays
3. **Validate early**: Check JSON format before business logic
4. **Handle errors**: Provide clear feedback on validation failures

### Hallucination Detection

1. **Always provide context**: Required for hallucination detection
2. **Use comprehensive context**: Include all relevant facts
3. **Test systematically**: Check numbers, names, dates, claims
4. **Compare carefully**: Verify every fact against context

### Prompt Alignment

1. **List all requirements**: Be explicit about all instructions
2. **Make instructions measurable**: Use concrete criteria
3. **Test incrementally**: Verify each instruction separately
4. **Provide examples**: Show good and bad outputs

### Summarization

1. **Use assessment questions**: Define what makes a good summary
2. **Balance brevity and completeness**: Include key facts only
3. **Check accuracy**: Ensure no distortion of original facts
4. **Verify no hallucinations**: Summary should not add information

## Common Issues

### Issue: JSON validation passes invalid data

**Solution**: Ensure Pydantic model matches your requirements exactly

```python
# Be specific with types
class Product(BaseModel):
    price: float  # Not 'str' or 'Any'
    in_stock: bool  # Not 'str'
    tags: List[str]  # Not just 'list'
```

### Issue: Hallucination metric too strict

**Solution**: Ensure context includes all necessary information

```python
# Bad - incomplete context
context = ["Company was founded in 2018"]

# Good - comprehensive context
context = [
    "Company was founded in 2018 in San Francisco",
    "Has 150 employees",
    "Revenue was $50M in 2023"
]
```

### Issue: Prompt alignment fails on minor details

**Solution**: Prioritize important requirements

```python
# Focus on critical instructions
prompt_instructions=[
    "Exactly 3 paragraphs",  # Critical
    "Business style",  # Critical
    "Include numbers",  # Important
    "Around 150 words"  # Flexible ("around" vs "exactly")
]
```

## Integration with Project

These tests complement the other modules:

- **RAG Metrics**: Focus on retrieval quality and context usage
- **Others Metrics**: Focus on output format, accuracy, and instruction following
- **MCP Tests**: Focus on tool usage and task completion
- **Agentic Tests**: Focus on multi-tool workflows

## Use Case Examples

### API Response Generation

```python
# Use JSON Correctness to validate API responses
test_case = LLMTestCase(
    input="Generate user profile API response",
    actual_output='{"id": 123, "name": "John", "email": "john@example.com"}'
)
```

### Customer Support Bot

```python
# Use Hallucination Metric to ensure accurate responses
test_case = LLMTestCase(
    input="What's our return policy?",
    actual_output="30-day returns with receipt",
    context=["Return policy: 30 days with receipt"]
)
```

### Content Generation

```python
# Use Prompt Alignment for blog posts, emails, etc.
test_case = LLMTestCase(
    input="Write blog post: Introduction (2 paragraphs), Benefits (3 bullets), Conclusion",
    actual_output="[generated content]"
)
```

### Document Processing

```python
# Use Summarization Metric for document abstracts
test_case = LLMTestCase(
    input="[long research paper]",
    actual_output="[summary]"
)
```

## Related Documentation

- [RAG Metrics](../rag_metrics/README.md)
- [MCP Tests](../mcp_tests/README.md)
- [Agentic Module](../agentic/README.md)
- [Core Modules](../core/README.md)
- [Setup Guide](../../SETUP.md)

## Further Reading

- [DeepEval Metrics Documentation](https://docs.deepeval.com/docs/metrics)
- [Pydantic Models](https://docs.pydantic.dev/)
- [Hallucination in LLMs](https://arxiv.org/abs/2311.05232)
- [Prompt Engineering Guide](https://www.promptingguide.ai/)
