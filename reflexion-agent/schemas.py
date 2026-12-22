from typing import List

from pydantic import BaseModel, Field

# These classes provide the Structured Output from the LLMs
class Reflection(BaseModel):
    # Information that was important but that the LLM didn't generate for us
    missing: str = Field(description="Critique of what is missing.")
    superfluous: str = Field(description="Critique of what is not needed")


class AnswerQuestion(BaseModel):
    """Answer the question."""
    answer: str = Field(description="~250 word detailed answer to the question.")
    reflection: Reflection = Field(description="Your reflection on the initial answer.")
    search_queries: List[str] = Field(description="1-3 search queries for researching improvements to address the critique of your current answer.")

# NOTE: this is derived from AnswerQuestion so it includes the answer, reflection, and search_queries fields
class ReviseAnswer(AnswerQuestion):
    """Revise your original answer to your question."""

    references: List[str] = Field(
        description="Citations motivating your updated answer."
    )