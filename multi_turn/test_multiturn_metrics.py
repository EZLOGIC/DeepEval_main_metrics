from openai import OpenAI
from deepeval.test_case import ConversationalTestCase, LLMTestCase
from deepeval.metrics import RoleAdherenceMetric, KnowledgeRetentionMetric, ConversationCompletenessMetric, TurnRelevancyMetric

class Chatbot:
    def __init__(self, role_description):
        self.role_description = role_description
        self.dialog_history = [{"role": "system", "content": role_description}]  # Dialog history
        self.turns_list = []  # List of turns as dictionaries
        self.client = OpenAI()  # Create client once
        self.role_metric = RoleAdherenceMetric(verbose_mode=True)
        self.memory_metric = KnowledgeRetentionMetric(threshold=0.5)
        self.completeness_metric = ConversationCompletenessMetric(threshold=0.5)
        self.turn_relevancy_metric = TurnRelevancyMetric(threshold=0.5)

    def generate_response(self, user_input):
        try:
            # Add user input to history
            self.dialog_history.append({"role": "user", "content": user_input})

            # Limit history to last 20 messages + system message
            if len(self.dialog_history) > 20:
                self.dialog_history = [self.dialog_history[0]] + self.dialog_history[-19:]

            # Generate response considering full dialog history
            response = self.client.chat.completions.create(
                model="gpt-4o",
                messages=self.dialog_history
            )

            # Get model response
            result = response.choices[0].message.content

            # Add chatbot response to history
            self.dialog_history.append({"role": "assistant", "content": result})

            # Create LLMTestCase for metrics
            llm_test_case = LLMTestCase(input=user_input, actual_output=result)

            # Add turns as dictionaries for ConversationalTestCase
            self.turns_list.append({"role": "user", "content": user_input})
            self.turns_list.append({"role": "assistant", "content": result})

            # Create ConversationalTestCase with dictionaries
            convo_test_case = ConversationalTestCase(chatbot_role=self.role_description, turns=self.turns_list)

            # Evaluate metrics in real-time
            self.role_metric.measure(convo_test_case)
            self.memory_metric.measure(convo_test_case)
            self.completeness_metric.measure(convo_test_case)

            print(f"\nRole Adherence Score: {self.role_metric.score}, Reason: {self.role_metric.reason}")
            print(f"Knowledge Retention Score: {self.memory_metric.score}, Reason: {self.memory_metric.reason}")
            print(f"Conversation Completeness Score: {self.completeness_metric.score}, Reason: {self.completeness_metric.reason}\n")

            return result

        except Exception as e:
            print(f"Error generating response: {e}")
            return "Sorry, an error occurred while processing your request."

    def evaluate_conversation(self):
        """Final evaluation of the dialog after conversation ends"""
        try:
            if not self.turns_list:
                print("No data to evaluate the dialog.")
                return

            # Create ConversationalTestCase for final evaluation
            convo_test_case = ConversationalTestCase(chatbot_role=self.role_description, turns=self.turns_list)

            # Evaluate Turn Relevancy metric for entire dialog
            self.turn_relevancy_metric.measure(convo_test_case)

            print("\n" + "="*50)
            print("FINAL DIALOG EVALUATION")
            print("="*50)
            print(f"Role Adherence Score: {self.role_metric.score}")
            print(f"Reason: {self.role_metric.reason}\n")
            print(f"Knowledge Retention Score: {self.memory_metric.score}")
            print(f"Reason: {self.memory_metric.reason}\n")
            print(f"Conversation Completeness Score: {self.completeness_metric.score}")
            print(f"Reason: {self.completeness_metric.reason}\n")
            print(f"Turn Relevancy Score: {self.turn_relevancy_metric.score}")
            print(f"Reason: {self.turn_relevancy_metric.reason}")
            print("="*50)

        except Exception as e:
            print(f"Error evaluating dialog: {e}")

chatbot = Chatbot(role_description="AI assistant for banking assistance")

while True:
    user_input = input("You: ")
    if user_input.lower() in ["exit", "quit"]:
        # Evaluate dialog on exit
        chatbot.evaluate_conversation()
        break
    bot_response = chatbot.generate_response(user_input)
    print(f"Bot: {bot_response}")
