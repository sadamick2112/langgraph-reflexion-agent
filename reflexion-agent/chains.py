import datetime

from dotenv import load_dotenv

load_dotenv()

# These output parsers will transform output into either a Dictionary or a Pydantic object
from langchain_core.output_parsers.openai_tools import (
    JsonOutputToolsParser,
    PydanticToolsParser
)

from langchain_core.messages import HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_openai import ChatOpenAI

from schemas import AnswerQuestion, ReviseAnswer

llm = ChatOpenAI(model="gpt-6.2-sol")

# This will convert the output to a dictionary
parser = JsonOutputToolsParser(return_id=True)

# This will convert the output to a Pydantic object by 
# searching for the Function invocation, invoking it, and transforming its output
parser_pydantic = PydanticToolsParser(tools=[AnswerQuestion])

# Reflexion Actor
# 1. Write the Reflexion Actor Prompt Template which consists of the main prompt.
#  We insert {time} and the {first_instruction}.
#  In our case the first_instructions will be to "write a 250 word essay"
# The returned Critique will be used later by the Revisor Agent.
# The returned Search Queries will be used in the Tool Execution node (with the Tavily search engine)
actor_prompt_template = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            """You are an expert researcher.
            Current time: {time}

            1. {first_instruction}
            2. Reflect and critique your answer. Be severe to maximize improvement.
            3. Recommend search queries to research information and improve your answer.
            """
        ),
        MessagesPlaceholder(variable_name="messages"),    # this placeholder has the UserRequest (HumanMessage)
        ("system", "Answer the user's question above using the required format.")  # user's question is above HumanMessage
    ]
).partial(   # partial method allows us to partially populate some placeholders we already know, this happens when we invoke the agent
    time=lambda: datetime.datetime.now().isoformat(),
)

# Use the Reflexion Actor Prompt with a first_instruction to derive the SYSTEM First Responder Prompt
first_responder_prompt_template = actor_prompt_template.partial(
    first_instruction="Provide a detailed ~250 word answer."
)

# We force the use of a specific tool and object response by setting the "tools" list and "tool_choice". 
# Otherwise, the LLM has the freedom to choose a tool.
# But how is AnswerQuestion a tool?  Answer is it is a "Structured-Output tool" because we used "bind_tools" 
# which "binds the specified schema to the model" (in this case "AnswerQuestion" Pydantic schema)
# NOTE: this is NOT the tool used for the Search
first_responder = first_responder_prompt_template | llm.bind_tools(
    tools=[AnswerQuestion], tool_choice="AnswerQuestion"
)

revise_instructions = """Revise your previous answer using the new information.
    - You should use the previous critique to add important information to your answer.
        - You MUST include numerical citations in your revised answer to ensure it can be verified.
        - Add a "References" section to the bottom of your answer (which does not count towards the word limit). In form of:
            - [1] https://example.com
            - [2] https://example.com
    - You should use the previous critique to remove superfluous information from your answer and make SURE it is not more than 250 words.
"""

revisor = actor_prompt_template.partial(
    first_instruction=revise_instructions
) | llm.bind_tools(tools=[ReviseAnswer], tool_choice="ReviseAnswer")


if __name__ == "__main__":
    # This is the User Request
    human_message = HumanMessage(
        content="Write about AI-Powered SOC / autonomous SOC problem domain, "
        " list startups that do that and raised capital."
    )

    chain = (
        first_responder_prompt_template
        | llm.bind_tools(tools=[AnswerQuestion], tool_choice="AnswerQuestion")
        | parser_pydantic
    )

    # This includes the User Request (HumanMessage) in the "messages" which will be the message history included
    # in the Responder Prompt
    res = chain.invoke(input={"messages": [human_message]})
    print(res)
