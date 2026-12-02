"""
agent.py
--------
A minimal example of a conversational agent using LangChain and Groq.

This script:
  1. Loads environment variables (e.g. GROQ_API_KEY) from a .env file.
  2. Defines an `Agent` class that wraps a Groq-hosted LLM.
  3. Exposes a `chat` method that generates a templated email, wraps it in a
     chat prompt, sends it to the LLM for translation, and prints the result.

Requires:
  - GROQ_API_KEY : API key for Groq.
"""

import os
from tempfile import template

import dotenv

dotenv.load_dotenv()
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_core.prompts import PromptTemplate, ChatPromptTemplate

# Load environment variables from a .env file.


class Agent:
    """A simple wrapper around a Groq-hosted chat model."""

    def __init__(self):
        """Initialize the Groq LLM.

        The model is configured with a temperature of 0.5, giving a balance
        between deterministic and creative responses.
        """
        self.llm = ChatGroq(
            model="openai/gpt-oss-20b",
            temperature=0.5,
        )

    def chat(self):
        """Generate an email, translate it via the LLM, and print the result.

        This method performs three main steps:
          1. Define a basic string template and format it into an email using
             `PromptTemplate`.
          2. Define a chat template meant for translation and combine it with
             the LLM using LangChain Expression Language (LCEL).
          3. Invoke the chain with the formatted email and print the translated
             output.
        """

        # 1. Define the email template string with placeholders.
        user_prompt_template = '''Dear {user_name}
        Apologizing for the bad experience, we will set an appointment to
        further discuss your problem.

        Sincerely
        {brand_name}
        '''

        # Instantiate the PromptTemplate and generate the final email string.
        email_prompt = PromptTemplate(input_variables = ['user_name', 'brand_name'], template=user_prompt_template)
        email_result = email_prompt.format(user_name="Annie Ibrahim", brand_name="AIKognitive")

        # 2. Create a structured ChatPromptTemplate for the translation task.
        # Placeholders ({origin}, {target}, {input}) will be filled in at invocation.
        chat_prompt = ChatPromptTemplate.from_messages([
            ('system', 'you are a translator from {origin} to {target} language'),
            ('human', '{input}')
        ])

        # (Commented out) Example of formatting the messages manually.
        # messages=chat_prompt.format_messages(
        #     origin='English',
        #     target='Urdu',
        #     input=email_result
        # )
        #
        # print(messages)

        # 3. Chain the prompt and the LLM together using LCEL (| operator).
        chain = chat_prompt | self.llm

        # Invoke the chain, passing the required variables for the template.
        response = chain.invoke(
            {'origin': 'English',
             'target': 'Urdu',
             'input': email_result}
        )

        # Print the final translated response from the LLM.
        print(response.content)


def main():
    """Entry point: create an Agent and invoke its chat method once."""
    agent = Agent()
    agent.chat()


if __name__ == "__main__":
    main()