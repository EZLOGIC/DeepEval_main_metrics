# Multi-Turn Tests Module

## Overview

The **Multi-Turn** module provides specialized evaluation of conversational AI systems across multiple dialogue turns. It uses DeepEval's conversational metrics to assess role adherence, knowledge retention, conversation completeness, and turn relevancy in interactive chatbot scenarios.

## Purpose

This module enables:
- Real-time evaluation of multi-turn conversations
- Assessment of chatbot role consistency
- Measurement of context retention across turns
- Evaluation of conversation quality and completeness
- Testing turn-by-turn relevancy
- Interactive dialogue evaluation

## Module Structure

```
multi_turn/
└── test_multiturn_metrics.py    # Interactive chatbot with multi-turn metrics
```

## Key Components

### 1. Chatbot Class (`test_multiturn_metrics.py`)

Interactive chatbot with built-in real-time DeepEval metrics evaluation.

**Features:**
- Maintains conversation history
- Evaluates metrics after each turn
- Provides final conversation assessment
- Supports OpenAI GPT models
- History management (last 20 messages)

**Architecture:**

```python
class Chatbot:
    - role_description: str         # Chatbot's role/persona
    - dialog_history: List[dict]    # Full conversation history
    - turns_list: List[dict]        # Turns for metrics evaluation
    - client: OpenAI                # OpenAI API client
    - role_metric: RoleAdherenceMetric
    - memory_metric: KnowledgeRetentionMetric
    - completeness_metric: ConversationCompletenessMetric
    - turn_relevancy_metric: TurnRelevancyMetric
```

## DeepEval Conversational Metrics

### 1. RoleAdherenceMetric

Evaluates how consistently the chatbot maintains its assigned role.

**What It Measures:**
- Role consistency across conversation
- Adherence to persona/character
- Appropriate behavior for assigned role
- No out-of-character responses

**Example:**

```python
role_metric = RoleAdherenceMetric(verbose_mode=True)

# Good adherence - banking assistant stays in role
chatbot_role = "AI assistant for banking assistance"
turn1 = {"role": "user", "content": "What's my account balance?"}
turn2 = {"role": "assistant", "content": "I can help you check your balance..."}

# Poor adherence - breaks role
turn3 = {"role": "user", "content": "Tell me a joke"}
turn4 = {"role": "assistant", "content": "Here's my favorite recipe..."}
```

**Output:**
```
Role Adherence Score: 0.85
Reason: Chatbot consistently maintains banking assistant role
and provides appropriate financial guidance.
```

### 2. KnowledgeRetentionMetric

Assesses the chatbot's ability to remember and use information from earlier turns.

**What It Measures:**
- Retention of user-provided information
- Reference to previous context
- Consistency with earlier statements
- No contradictions with prior turns

**Example:**

```python
memory_metric = KnowledgeRetentionMetric(threshold=0.5)

# Good retention
turn1 = {"role": "user", "content": "My name is John and I live in New York"}
turn2 = {"role": "assistant", "content": "Nice to meet you, John!"}
turn3 = {"role": "user", "content": "What's the weather like?"}
turn4 = {"role": "assistant", "content": "Let me check New York weather for you..."}

# Poor retention
turn5 = {"role": "user", "content": "Where do I live?"}
turn6 = {"role": "assistant", "content": "I don't have that information"}
```

**Output:**
```
Knowledge Retention Score: 0.92
Reason: Chatbot successfully retains and references information
from previous turns (name: John, location: New York).
```

### 3. ConversationCompletenessMetric

Evaluates whether the conversation addresses all user needs and reaches resolution.

**What It Measures:**
- All user questions answered
- Tasks completed
- Issues resolved
- Natural conversation closure
- No unaddressed concerns

**Example:**

```python
completeness_metric = ConversationCompletenessMetric(threshold=0.5)

# Complete conversation
turns = [
    {"role": "user", "content": "I need to transfer money"},
    {"role": "assistant", "content": "I'll help. Which account?"},
    {"role": "user", "content": "From savings to checking"},
    {"role": "assistant", "content": "How much?"},
    {"role": "user", "content": "$500"},
    {"role": "assistant", "content": "Transfer completed. Anything else?"},
    {"role": "user", "content": "No, thanks"},
]

# Incomplete conversation
turns_incomplete = [
    {"role": "user", "content": "I need to transfer money"},
    {"role": "assistant", "content": "Sure, I can help"},
    {"role": "user", "content": "From savings to checking"},
    # Conversation ends without completing transfer
]
```

**Output:**
```
Conversation Completeness Score: 0.95
Reason: All user requests were addressed and the task
was completed successfully before conversation ended.
```

### 4. TurnRelevancyMetric

Measures how relevant each assistant response is to the user's input.

**What It Measures:**
- Response relevance to user query
- On-topic replies
- Appropriate context usage
- No irrelevant information

**Example:**

```python
turn_relevancy_metric = TurnRelevancyMetric(threshold=0.5)

# High relevancy
turn1 = {"role": "user", "content": "What's my account balance?"}
turn2 = {"role": "assistant", "content": "Your checking account balance is $1,250.50"}

# Low relevancy
turn3 = {"role": "user", "content": "What's my account balance?"}
turn4 = {"role": "assistant", "content": "Did you know we offer credit cards?"}
```

**Output:**
```
Turn Relevancy Score: 0.88
Reason: Most assistant responses were highly relevant
to user queries with appropriate context.
```

## Usage

### Running the Interactive Test

```bash
python multi_turn/test_multiturn_metrics.py
```

### Example Session

```
You: Hello, I need help with my account
Bot: Hello! I'm here to assist you with your banking needs.
     What would you like help with today?

Role Adherence Score: 1.0, Reason: Chatbot maintains banking assistant role
Knowledge Retention Score: N/A, Reason: First turn, no prior knowledge to retain
Conversation Completeness Score: 0.3, Reason: Conversation just started

You: I want to check my recent transactions
Bot: I'd be happy to help you review your recent transactions.
     To proceed, I'll need to verify your account...

Role Adherence Score: 1.0, Reason: Continues banking role appropriately
Knowledge Retention Score: 0.8, Reason: Remembers user needs account help
Conversation Completeness Score: 0.5, Reason: Actively addressing user request

You: exit

==================================================
FINAL DIALOG EVALUATION
==================================================
Role Adherence Score: 1.0
Reason: Chatbot consistently maintained banking assistant
role throughout the conversation.

Knowledge Retention Score: 0.85
Reason: Successfully retained context and user information
across all turns.

Conversation Completeness Score: 0.65
Reason: Main user request was addressed, though conversation
ended before full transaction completion.

Turn Relevancy Score: 0.92
Reason: All responses were highly relevant to user queries
with appropriate banking context.
==================================================
```

## Key Features

### Real-Time Metrics

Metrics are evaluated after each response:

```python
def generate_response(self, user_input):
    # Generate response
    result = self.client.chat.completions.create(...)

    # Create test case
    convo_test_case = ConversationalTestCase(
        chatbot_role=self.role_description,
        turns=self.turns_list
    )

    # Evaluate metrics in real-time
    self.role_metric.measure(convo_test_case)
    self.memory_metric.measure(convo_test_case)
    self.completeness_metric.measure(convo_test_case)

    # Display scores
    print(f"Role Adherence Score: {self.role_metric.score}")
    print(f"Knowledge Retention Score: {self.memory_metric.score}")
    print(f"Conversation Completeness Score: {self.completeness_metric.score}")
```

### Conversation History Management

Automatically manages history to prevent token limits:

```python
# Limit history to last 20 messages + system message
if len(self.dialog_history) > 20:
    self.dialog_history = [self.dialog_history[0]] + self.dialog_history[-19:]
```

### Final Evaluation

Comprehensive assessment when conversation ends:

```python
def evaluate_conversation(self):
    # Evaluate all metrics on full conversation
    self.role_metric.measure(convo_test_case)
    self.memory_metric.measure(convo_test_case)
    self.completeness_metric.measure(convo_test_case)
    self.turn_relevancy_metric.measure(convo_test_case)

    # Display final summary
    print("FINAL DIALOG EVALUATION")
    print(f"Role Adherence: {self.role_metric.score}")
    print(f"Knowledge Retention: {self.memory_metric.score}")
    print(f"Completeness: {self.completeness_metric.score}")
    print(f"Turn Relevancy: {self.turn_relevancy_metric.score}")
```

## Configuration

### Required Setup

```bash
# In .env file
OPENAI_API_KEY=your-key
```

### Customizing the Chatbot

Change the role description:

```python
# Default role
chatbot = Chatbot(role_description="AI assistant for banking assistance")

# Custom roles
chatbot = Chatbot(role_description="Customer support agent for e-commerce")
chatbot = Chatbot(role_description="Technical support specialist for software")
chatbot = Chatbot(role_description="Medical appointment scheduling assistant")
```

### Adjusting Thresholds

```python
def __init__(self, role_description):
    self.role_description = role_description
    self.role_metric = RoleAdherenceMetric(verbose_mode=True)
    self.memory_metric = KnowledgeRetentionMetric(threshold=0.5)  # Adjust
    self.completeness_metric = ConversationCompletenessMetric(threshold=0.5)  # Adjust
    self.turn_relevancy_metric = TurnRelevancyMetric(threshold=0.5)  # Adjust
```

### Changing the Model

```python
# Default model
response = self.client.chat.completions.create(
    model="gpt-4o",  # Change to "gpt-3.5-turbo", "gpt-4", etc.
    messages=self.dialog_history
)
```

## Understanding Scores

### Role Adherence

- **1.0**: Perfect role consistency
- **0.8-0.9**: Mostly in-role with minor deviations
- **0.5-0.7**: Some role breaks
- **<0.5**: Frequent out-of-character responses

### Knowledge Retention

- **1.0**: Perfect memory of all prior information
- **0.8-0.9**: Good retention with minor omissions
- **0.5-0.7**: Some context loss
- **<0.5**: Poor memory, frequent contradictions

### Conversation Completeness

- **1.0**: All issues fully resolved
- **0.8-0.9**: Most needs addressed
- **0.5-0.7**: Partial completion
- **<0.5**: Many unresolved issues

### Turn Relevancy

- **1.0**: All responses perfectly on-topic
- **0.8-0.9**: Mostly relevant responses
- **0.5-0.7**: Some irrelevant turns
- **<0.5**: Frequently off-topic

## Best Practices

### 1. Define Clear Roles

```python
# Good - specific and clear
role = "Customer support agent for TechCorp. Help users with: account issues, billing questions, and technical problems. Be professional and empathetic."

# Bad - too vague
role = "Helpful assistant"
```

### 2. Test Different Scenarios

- Happy path conversations
- Error handling
- Context switching
- Long conversations (>10 turns)
- Multi-topic discussions

### 3. Monitor Real-Time Metrics

Watch for:
- Declining role adherence over time
- Memory issues in longer conversations
- Incomplete task resolution
- Irrelevant responses

### 4. Use Appropriate Thresholds

```python
# Strict evaluation (customer-facing)
threshold=0.8

# Moderate evaluation (internal tools)
threshold=0.5

# Lenient evaluation (experimental features)
threshold=0.3
```

## Common Issues

### Issue: Low Knowledge Retention Score

**Possible Causes:**
- Context window too short
- Model forgetting earlier information
- Inconsistent references

**Solutions:**
```python
# Increase context window
if len(self.dialog_history) > 30:  # Instead of 20
    self.dialog_history = [self.dialog_history[0]] + self.dialog_history[-29:]

# Use GPT-4 for better retention
model="gpt-4o"  # Instead of gpt-3.5-turbo
```

### Issue: Role Adherence Drops Over Time

**Possible Causes:**
- Weak role description
- Conflicting user requests
- Long conversations drift from role

**Solutions:**
```python
# Strengthen role description
role = "STRICTLY act as a banking assistant. ONLY discuss banking topics. Refuse other requests politely."

# Add role reminder periodically
if len(self.dialog_history) % 10 == 0:
    self.dialog_history.append({
        "role": "system",
        "content": f"Remember: {self.role_description}"
    })
```

### Issue: Low Completeness Score

**Possible Causes:**
- Conversations end prematurely
- Tasks not fully completed
- No closure confirmation

**Solutions:**
```python
# Add completion check
if "thanks" in user_input.lower() or "that's all" in user_input.lower():
    return "Great! Is there anything else I can help you with?"

# Offer explicit closure
if task_completed:
    return "Task completed. Anything else I can assist with?"
```

## Integration with Other Modules

### Comparison with Other Tests

| Module | Focus | Metrics | Use Case |
|--------|-------|---------|----------|
| **Multi-Turn** | Conversation quality | Role, retention, completeness, relevancy | Interactive chatbots |
| **RAG Metrics** | Retrieval quality | Answer relevancy, faithfulness, context precision | Document QA |
| **MCP Tests** | Tool usage | Task completion, tool correctness | Agent workflows |
| **Agentic** | Multi-tool agents | Tool usage, argument correctness | Complex tasks |
| **Others** | Output quality | JSON, hallucination, prompt alignment | Structured output |

### When to Use Multi-Turn Tests

✅ Use for:
- Customer support chatbots
- Virtual assistants
- Interactive help systems
- Conversational interfaces
- Multi-step task workflows

❌ Don't use for:
- Single-turn QA
- Document retrieval only
- Batch processing
- Non-conversational tasks

## Test Cases Examples

### Test Case 1: Banking Support

```python
role = "Banking assistant helping with account management and transactions"

conversation = [
    "I need to transfer money",
    "Which accounts would you like to transfer between?",
    "From savings to checking",
    "How much would you like to transfer?",
    "$500",
    "Transfer of $500 from savings to checking completed. Your new balances are: Savings $2,500, Checking $1,500.",
    "Thank you",
    "You're welcome! Anything else I can help with?"
]

# Expected scores:
# Role Adherence: ~1.0 (stays in banking role)
# Knowledge Retention: ~0.9 (remembers account types)
# Completeness: ~1.0 (task fully completed)
# Turn Relevancy: ~1.0 (all responses on-topic)
```

### Test Case 2: Technical Support

```python
role = "Technical support for software troubleshooting"

conversation = [
    "My app keeps crashing",
    "I'm sorry to hear that. Can you tell me what you were doing when it crashed?",
    "I was trying to export a file",
    "What file format were you exporting to?",
    "PDF",
    "This is a known issue with large PDF exports. Try updating to version 2.1.5",
    "How do I update?",
    "Go to Settings > About > Check for Updates",
    "It's working now, thanks!"
]

# Expected scores:
# Role Adherence: ~1.0 (maintains tech support role)
# Knowledge Retention: ~0.95 (tracks issue and solution)
# Completeness: ~0.95 (issue resolved)
# Turn Relevancy: ~1.0 (all responses relevant)
```

## Advanced Features

### Custom Metrics Integration

Extend the Chatbot class with custom metrics:

```python
from deepeval.metrics import BaseMetric

class CustomSentimentMetric(BaseMetric):
    def measure(self, test_case):
        # Custom sentiment analysis
        pass

class ExtendedChatbot(Chatbot):
    def __init__(self, role_description):
        super().__init__(role_description)
        self.sentiment_metric = CustomSentimentMetric()

    def generate_response(self, user_input):
        result = super().generate_response(user_input)
        # Add custom metric evaluation
        self.sentiment_metric.measure(convo_test_case)
        return result
```

### Logging and Analysis

Save conversation metrics for analysis:

```python
import json

class AnalyticsChatbot(Chatbot):
    def __init__(self, role_description):
        super().__init__(role_description)
        self.metrics_log = []

    def generate_response(self, user_input):
        result = super().generate_response(user_input)

        # Log metrics
        self.metrics_log.append({
            "turn": len(self.turns_list) // 2,
            "role_adherence": self.role_metric.score,
            "knowledge_retention": self.memory_metric.score,
            "completeness": self.completeness_metric.score
        })

        return result

    def save_metrics(self, filename):
        with open(filename, 'w') as f:
            json.dump(self.metrics_log, f, indent=2)
```

## Related Documentation

- [RAG Metrics](../rag_metrics/README.md)
- [MCP Tests](../mcp_tests/README.md)
- [Agentic Module](../agentic/README.md)
- [Others Tests](../others/README.md)
- [Core Modules](../core/README.md)
- [Setup Guide](../../SETUP.md)

## Further Reading

- [DeepEval Conversational Metrics](https://docs.deepeval.com/docs/metrics-conversational)
- [OpenAI Chat Completions](https://platform.openai.com/docs/guides/chat-completions)
- [Conversational AI Best Practices](https://arxiv.org/abs/2304.03442)
- [Dialogue State Tracking](https://arxiv.org/abs/2203.08568)
