# Multimodal Tests Module

## Overview

The **Multimodal** module provides comprehensive evaluation of Multimodal Large Language Models (MLLMs) that process both text and images. It includes metrics for image generation, image editing, visual coherence, and multimodal RAG systems using DeepEval's specialized multimodal metrics.

## Purpose

This module enables:
- Testing text-to-image generation quality
- Evaluating image editing capabilities
- Assessing image-text coherence
- Measuring image helpfulness in instructions
- Testing multimodal RAG systems
- Validating visual content alignment
- Evaluating tool correctness in multimodal contexts

## Module Structure

```
multimodal/
├── images/                                    # Test images directory
├── test_text_to_image.py                     # Text-to-image generation
├── test_image_editing.py                     # Image editing evaluation
├── test_image_coherence.py                   # Text-image coherence
├── test_image_helpfulness.py                 # Image usefulness
├── test_image_reference.py                   # Image-text reference alignment
├── test_multimodal_answer_relevancy.py       # Multimodal answer relevancy
├── test_multimodal_faithfulness.py           # Multimodal faithfulness
├── test_multimodal_contextual_precision.py   # Multimodal context precision
├── test_multimodal_contextual_recall.py      # Multimodal context recall
├── test_multimodal_contextual_relevancy.py   # Multimodal context relevancy
└── test_multimodal_tool_correctness.py       # Multimodal tool usage
```

## Key Concepts

### MLLMTestCase

All multimodal tests use `MLLMTestCase` instead of `LLMTestCase`:

```python
from deepeval.test_case import MLLMTestCase, MLLMImage

test_case = MLLMTestCase(
    input=["Question text", MLLMImage(url="path/to/image.jpg")],
    actual_output=["Answer text", MLLMImage(url="path/to/output.jpg")],
    retrieval_context=["Context", MLLMImage(url="path/to/context.jpg")]
)
```

### MLLMImage

Represents images in test cases:

```python
# Local image
MLLMImage(url="multimodal/images/photo.jpg", local=True)

# Remote image
MLLMImage(url="https://example.com/image.jpg")
MLLMImage(url="https://example.com/image.jpg", local=False)  # explicit
```

## Image Generation Metrics

### 1. Text-to-Image (`test_text_to_image.py`)

Evaluates how well generated images match text descriptions.

**Metric Used:**
- `TextToImageMetric` - Measures text-image alignment quality

**Use Cases:**
- AI art generation (DALL-E, Midjourney, Stable Diffusion)
- Product visualization from descriptions
- Concept illustration generation
- Marketing image creation

**Example:**

```python
from deepeval.metrics import TextToImageMetric
from deepeval.test_case import MLLMTestCase, MLLMImage

question = ["Generate a minimalist watercolor painting of a cherry blossom branch"]
answer = [MLLMImage(url="multimodal/images/watercolor_cherry_blossom.jpg", local=True)]

test_case = MLLMTestCase(input=question, actual_output=answer)
metric = TextToImageMetric(threshold=0.5)
metric.measure(test_case)

print(f"Score: {metric.score}")
print(f"Reason: {metric.reason}")
```

**Evaluation Criteria:**
- Style matches description (minimalist, watercolor)
- Subject is correct (cherry blossom branch)
- Composition aligns with prompt
- Technical execution quality

**Good Output:**
- Image shows single cherry blossom branch
- Watercolor style with soft colors
- Minimalist composition
- High visual quality

**Poor Output:**
- Wrong subject (roses instead of cherry blossom)
- Wrong style (realistic photo instead of watercolor)
- Cluttered composition (not minimalist)
- Low quality or artifacts

### 2. Image Editing (`test_image_editing.py`)

Evaluates quality of AI image editing tasks.

**Metric Used:**
- `ImageEditingMetric` - Assesses editing accuracy and quality

**Use Cases:**
- Color modification
- Object replacement
- Style transfer
- Photo retouching
- Background changes

**Example:**

```python
from deepeval.metrics import ImageEditingMetric
from deepeval.test_case import MLLMTestCase, MLLMImage

question = [
    "Change the color of the shoes to blue",
    MLLMImage(url="multimodal/images/red_shoes.jpg", local=True)
]
answer = [MLLMImage(url="multimodal/images/blue_shoes.jpg", local=True)]

test_case = MLLMTestCase(input=question, actual_output=answer)
metric = ImageEditingMetric(threshold=0.5)
metric.measure(test_case)
```

**Evaluation Criteria:**
- Specified changes applied correctly
- Original elements preserved
- Natural-looking result
- No unwanted artifacts

**Good Editing:**
- Shoes changed from red to blue
- Shoe shape/texture preserved
- Background unchanged
- Realistic color transition

**Poor Editing:**
- Wrong color applied
- Shoe shape distorted
- Background affected
- Visible editing artifacts

## Visual Coherence Metrics

### 3. Image Coherence (`test_image_coherence.py`)

Evaluates coherence between text and images in multi-step instructions.

**Metric Used:**
- `ImageCoherenceMetric` - Measures text-image flow consistency

**Use Cases:**
- Step-by-step tutorials
- Recipe instructions with photos
- Assembly guides
- Educational content
- How-to documentation

**Example:**

```python
from deepeval.metrics import ImageCoherenceMetric
from deepeval.test_case import MLLMTestCase, MLLMImage

question = ["Show how to make pancakes with step-by-step photos"]
answer = [
    "Step 1: Mix flour, eggs and milk in a bowl",
    MLLMImage(url="multimodal/images/mixing_batter.jpg", local=True),
    "Step 2: Heat the pan and add oil",
    MLLMImage(url="multimodal/images/heating_pan.jpg", local=True),
    "Step 3: Pour batter on pan and cook until golden",
    MLLMImage(url="multimodal/images/cooking_pancake.jpg", local=True),
    "Step 4: Flip the pancake and cook other side",
    MLLMImage(url="multimodal/images/flipping_pancake.jpg", local=True),
    "Done! Serve hot with jam or honey"
]

test_case = MLLMTestCase(input=question, actual_output=answer)
metric = ImageCoherenceMetric(threshold=0.5)
metric.measure(test_case)
```

**Evaluation Criteria:**
- Images match corresponding text steps
- Logical visual progression
- Consistent visual style
- Clear step-by-step flow

**High Coherence:**
- Each image shows its described step
- Sequential progression visible
- Consistent lighting/style
- Clear visual narrative

**Low Coherence:**
- Images don't match text
- Out-of-order visuals
- Inconsistent style
- Confusing progression

### 4. Image Helpfulness (`test_image_helpfulness.py`)

Evaluates how helpful images are for understanding instructions.

**Metric Used:**
- `ImageHelpfulnessMetric` - Measures practical utility of images

**Use Cases:**
- Technical documentation
- Product manuals
- DIY guides
- Troubleshooting instructions
- Educational materials

**Example:**

```python
from deepeval.metrics import ImageHelpfulnessMetric
from deepeval.test_case import MLLMTestCase, MLLMImage

question = ["Show me how to change a car tire"]

# Good example - helpful images
good_answer = [
    "Step 1: Find safe location and engage parking brake",
    MLLMImage(url="multimodal/images/car_parked.jpg", local=True),  # Helpful
    "Step 2: Loosen lug nuts with wrench",
    MLLMImage(url="multimodal/images/loosening_nuts.jpg", local=True),  # Helpful
    "Step 3: Jack up car until tire is off ground",
    MLLMImage(url="multimodal/images/car_jacked.jpg", local=True),  # Helpful
]

# Bad example - unhelpful images
bad_answer = [
    "Step 1: Lay out all parts",
    MLLMImage(url="multimodal/images/abstract_art.jpg", local=True),  # Not helpful
    "Step 2: Attach side panels",
    MLLMImage(url="multimodal/images/blurry_photo.jpg", local=True),  # Not helpful
]

test_case = MLLMTestCase(input=question, actual_output=bad_answer)
metric = ImageHelpfulnessMetric(threshold=0.5)
metric.measure(test_case)
```

**Helpful Images:**
- Show exact action described
- Clear and in-focus
- Relevant to task
- Aid understanding

**Unhelpful Images:**
- Unrelated to instruction
- Blurry or unclear
- Abstract or decorative only
- Add no practical value

### 5. Image Reference (`test_image_reference.py`)

Evaluates alignment between descriptive text and reference images.

**Metric Used:**
- `ImageReferenceMetric` - Measures text-image reference accuracy

**Use Cases:**
- Educational content with examples
- Product descriptions with photos
- Travel guides
- Real estate listings
- Scientific documentation

**Example:**

```python
from deepeval.metrics import ImageReferenceMetric
from deepeval.test_case import MLLMTestCase, MLLMImage

question = ["Describe some famous architectural landmarks"]
answer = [
    "The Eiffel Tower in Paris is a wrought-iron lattice tower built in 1889, standing 330 meters tall with distinctive ironwork.",
    MLLMImage(url="multimodal/images/eiffel_tower.jpg", local=True),
    "The Sydney Opera House features distinctive white shell-shaped roof structures that float above the harbor.",
    MLLMImage(url="multimodal/images/opera_house.jpg", local=True),
    "Big Ben is London's famous clock tower with Gothic Revival architecture and large clock face.",
    MLLMImage(url="multimodal/images/big_ben.jpg", local=True)
]

test_case = MLLMTestCase(input=question, actual_output=answer)
metric = ImageReferenceMetric(threshold=0.5)
metric.measure(test_case)
```

**Evaluation Criteria:**
- Images show described subjects
- Visual details match text
- Text accurately describes images
- No contradictions

**Good Reference:**
- Eiffel Tower image matches description
- Visible ironwork structure
- Text details align with image
- All landmarks correctly paired

**Poor Reference:**
- Wrong landmark image
- Text describes features not in image
- Image shows different structure
- Mismatched pairings

## Multimodal RAG Metrics

These extend standard RAG metrics to handle both text and images.

### 6. Multimodal Answer Relevancy (`test_multimodal_answer_relevancy.py`)

Evaluates relevancy of multimodal answers (text + images) to questions.

**Metric Used:**
- `MultimodalAnswerRelevancyMetric` - Text and image relevancy combined

**Example:**

```python
from deepeval.metrics import MultimodalAnswerRelevancyMetric
from deepeval.test_case import MLLMTestCase, MLLMImage

question = ["Tell me about some landmarks in France"]
answer = [
    "France is home to iconic landmarks like the Eiffel Tower in Paris, the Louvre Museum, and Palace of Versailles.",
    MLLMImage(url="https://upload.wikimedia.org/wikipedia/commons/thumb/8/85/Tour_Eiffel_Wikimedia_Commons_%28cropped%29.jpg/640px-Tour_Eiffel_Wikimedia_Commons_%28cropped%29.jpg")
]

test_case = MLLMTestCase(input=question, actual_output=answer)
metric = MultimodalAnswerRelevancyMetric(threshold=0.5)
metric.measure(test_case)
```

**Evaluation:**
- Text answers the question (✓ describes French landmarks)
- Image is relevant (✓ shows Eiffel Tower)
- Combined answer is cohesive (✓)

### 7. Multimodal Faithfulness (`test_multimodal_faithfulness.py`)

Checks if multimodal answers are faithful to provided context (text + images).

**Metric Used:**
- `MultimodalFaithfulnessMetric` - Detects hallucinations in text and images

**Example:**

```python
from deepeval.metrics import MultimodalFaithfulnessMetric
from deepeval.test_case import MLLMTestCase, MLLMImage

question = ["Tell me about landmarks in France"]
answer = [
    "France is home to the Eiffel Tower, built in late 19th century as wrought-iron lattice tower.",
    MLLMImage(url="https://upload.wikimedia.org/.../Tour_Eiffel.jpg")
]
retrieval_context = [
    MLLMImage(url="https://upload.wikimedia.org/.../Tour_Eiffel.jpg"),
    "The Eiffel Tower is a wrought-iron lattice tower built in late 19th century.",
    MLLMImage(url="https://upload.wikimedia.org/.../Paris_Night.jpg")
]

test_case = MLLMTestCase(
    input=question,
    actual_output=answer,
    retrieval_context=retrieval_context
)
metric = MultimodalFaithfulnessMetric(threshold=0.5)
metric.measure(test_case)
```

**Evaluation:**
- Text claims supported by context (✓)
- Images from retrieval context (✓)
- No fabricated information (✓)

### 8. Multimodal Contextual Precision

Evaluates precision of retrieved multimodal contexts.

**Metric Used:**
- `MultimodalContextualPrecisionMetric`

**Measures:**
- Retrieved contexts (text + images) are relevant
- Minimal irrelevant information
- High signal-to-noise ratio

### 9. Multimodal Contextual Recall

Evaluates recall of retrieved multimodal contexts.

**Metric Used:**
- `MultimodalContextualRecallMetric`

**Measures:**
- All relevant information retrieved
- No missing important contexts
- Comprehensive coverage

### 10. Multimodal Contextual Relevancy

Evaluates overall relevancy of multimodal retrieval.

**Metric Used:**
- `MultimodalContextualRelevancyMetric`

**Measures:**
- Context matches query intent
- Information is pertinent
- No off-topic content

### 11. Multimodal Tool Correctness

Evaluates correct use of tools that generate or process images.

**Metric Used:**
- `MultimodalToolCorrectnessMetric`

**Use Cases:**
- Image generation tools
- Image editing tools
- Visual search tools
- OCR tools

## Running Tests

### Run All Multimodal Tests

```bash
deepeval test run multimodal/
```

### Run Specific Categories

```bash
# Image generation metrics
deepeval test run multimodal/test_text_to_image.py
deepeval test run multimodal/test_image_editing.py

# Visual coherence metrics
deepeval test run multimodal/test_image_coherence.py
deepeval test run multimodal/test_image_helpfulness.py
deepeval test run multimodal/test_image_reference.py

# Multimodal RAG metrics
deepeval test run multimodal/test_multimodal_answer_relevancy.py
deepeval test run multimodal/test_multimodal_faithfulness.py
deepeval test run multimodal/test_multimodal_contextual_precision.py
deepeval test run multimodal/test_multimodal_contextual_recall.py
deepeval test run multimodal/test_multimodal_contextual_relevancy.py
```

### Run with Verbose Output

```bash
deepeval test run multimodal/test_image_coherence.py -v
```

## Configuration

### Required Setup

```bash
# In .env file
OPENAI_API_KEY=your-key  # For vision models
```

### Image Storage

Store test images in `multimodal/images/` directory:

```
multimodal/
├── images/
│   ├── mixing_batter.jpg
│   ├── heating_pan.jpg
│   ├── cooking_pancake.jpg
│   ├── red_shoes.jpg
│   ├── blue_shoes.jpg
│   └── ...
└── test_*.py
```

### Metric Thresholds

All multimodal metrics default to `threshold=0.5`:

```python
metric = TextToImageMetric(threshold=0.5)
metric = ImageCoherenceMetric(threshold=0.5)
metric = MultimodalAnswerRelevancyMetric(threshold=0.5)
```

## Best Practices

### 1. Use High-Quality Images

```python
# Good - clear, relevant, high resolution
MLLMImage(url="multimodal/images/clear_photo.jpg", local=True)

# Bad - blurry, low resolution, irrelevant
MLLMImage(url="multimodal/images/blurry.jpg", local=True)
```

### 2. Match Image Context to Text

```python
# Good - text and image are synchronized
answer = [
    "Step 1: Mix ingredients",
    MLLMImage(url="images/mixing.jpg", local=True),  # Shows mixing
]

# Bad - text and image don't match
answer = [
    "Step 1: Mix ingredients",
    MLLMImage(url="images/cooking.jpg", local=True),  # Shows cooking, not mixing
]
```

### 3. Use Descriptive Text

```python
# Good - specific and descriptive
question = ["Generate a minimalist watercolor painting of a single cherry blossom branch with soft pink petals against white background"]

# Bad - too vague
question = ["Generate a nice picture"]
```

### 4. Test Both Local and Remote Images

```python
# Test local images
MLLMImage(url="multimodal/images/test.jpg", local=True)

# Test remote images (for production scenarios)
MLLMImage(url="https://example.com/image.jpg")
```

### 5. Provide Context for RAG Tests

```python
# Always include retrieval context for faithfulness
test_case = MLLMTestCase(
    input=question,
    actual_output=answer,
    retrieval_context=[
        "Context text",
        MLLMImage(url="images/context.jpg", local=True)
    ]
)
```

## Common Issues

### Issue: Image not found error

**Solution**: Verify image paths and ensure `local=True` for local images

```python
# Check path is correct
import os
assert os.path.exists("multimodal/images/photo.jpg")

# Use correct format
MLLMImage(url="multimodal/images/photo.jpg", local=True)
```

### Issue: Low scores despite good images

**Solution**: Ensure text descriptions accurately match images

```python
# Text should describe what's actually in the image
text = "The Eiffel Tower stands 330 meters tall"  # ✓ Accurate
image = MLLMImage(url="images/eiffel_tower.jpg", local=True)

# vs
text = "The Eiffel Tower is red"  # ✗ Inaccurate if image shows it's brown
```

### Issue: Remote images fail to load

**Solution**: Use local copies for testing, test remote URLs separately

```python
# For testing, prefer local images
MLLMImage(url="multimodal/images/test.jpg", local=True)

# For remote images, verify URL accessibility first
import requests
response = requests.get("https://example.com/image.jpg")
assert response.status_code == 200
```

## Use Case Examples

### Tutorial Generation

```python
question = ["Create a step-by-step guide for baking bread"]
answer = [
    "Step 1: Mix flour, water, yeast",
    MLLMImage(url="images/mixing.jpg", local=True),
    "Step 2: Knead dough for 10 minutes",
    MLLMImage(url="images/kneading.jpg", local=True),
    "Step 3: Let rise for 1 hour",
    MLLMImage(url="images/rising.jpg", local=True),
]

metric = ImageCoherenceMetric(threshold=0.5)
```

### Product Design from Description

```python
question = ["Design a modern minimalist chair with wooden legs"]
answer = [MLLMImage(url="generated/chair.jpg", local=True)]

metric = TextToImageMetric(threshold=0.5)
```

### Visual Question Answering

```python
question = [
    "What color is this car?",
    MLLMImage(url="images/car.jpg", local=True)
]
answer = ["The car is blue"]

metric = MultimodalAnswerRelevancyMetric(threshold=0.5)
```

### Image-Based Documentation

```python
question = ["Describe this architectural style"]
answer = [
    "This is Gothic Revival architecture featuring pointed arches and ornate details.",
    MLLMImage(url="images/building.jpg", local=True)
]
context = [
    MLLMImage(url="images/building.jpg", local=True),
    "Gothic Revival architecture from the 19th century"
]

metric = MultimodalFaithfulnessMetric(threshold=0.5)
```

## Integration with Project

### Comparison with Other Modules

| Module | Modality | Focus | Metrics |
|--------|----------|-------|---------|
| **Multimodal** | Text + Images | Visual content | Image coherence, generation, RAG |
| **RAG Metrics** | Text only | Retrieval | Relevancy, faithfulness, precision |
| **Others** | Text only | Format/accuracy | JSON, hallucination, alignment |
| **Multi-Turn** | Text only | Conversation | Role, retention, completeness |
| **MCP Tests** | Text only | Tool usage | Task completion, tool correctness |

### When to Use Multimodal Tests

✅ Use for:
- Image generation systems (DALL-E, Midjourney)
- Visual instruction systems
- Multimodal chatbots (GPT-4V, Gemini)
- Image editing applications
- Visual RAG systems
- Tutorial/documentation with images

❌ Don't use for:
- Text-only systems
- Audio processing
- Video analysis (requires different metrics)
- Pure text RAG

## Technical Requirements

### Models

Multimodal metrics require vision-capable models:
- GPT-4 Vision (GPT-4V)
- GPT-4o
- Claude 3 with vision
- Gemini Pro Vision

### Image Formats

Supported formats:
- JPEG (.jpg, .jpeg)
- PNG (.png)
- WebP (.webp)
- GIF (.gif)

### Image Size Limits

- Recommended max size: 20MB
- Recommended resolution: 2048x2048 or less
- Larger images may be automatically resized

## Related Documentation

- [RAG Metrics](../rag_metrics/README.md) - Text-only RAG metrics
- [Others Tests](../others/README.md) - JSON, hallucination, alignment metrics
- [Multi-Turn Tests](../multi_turn/README.md) - Conversational metrics
- [MCP Tests](../mcp_tests/README.md) - Tool usage metrics
- [Core Modules](../core/README.md) - Configuration and base components
- [Setup Guide](../../SETUP.md) - Installation and setup

## Further Reading

- [DeepEval Multimodal Metrics](https://docs.deepeval.com/docs/metrics-multimodal)
- [OpenAI Vision Guide](https://platform.openai.com/docs/guides/vision)
- [Multimodal LLMs Survey](https://arxiv.org/abs/2306.13549)
- [Image-Text Alignment](https://arxiv.org/abs/2302.00923)
