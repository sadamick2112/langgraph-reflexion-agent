from dotenv import load_dotenv

load_dotenv()

from langchain_core.tools import StructuredTool
from langchain_tavily import TavilySearch
from langgraph.prebuilt import ToolNode

from schemas import AnswerQuestion, ReviseAnswer

# configure the TavilySearch tool
tavily_tool = TavilySearch(max_results=5)

# method to for executing the search queries via the TavilySearch tool
# this runs the searches in concurrently (via batch)
def run_queries(search_queries: list[str], **kwargs):
    """Run the generated queries."""
    return tavily_tool.batch([{"query": query} for query in search_queries])

# Create ToolNode to execute search tool and return structured output defined by Pydantic classes
# This ToolNode contains 2 different tools. One returns the AnswerQuestion object for the Responder. 
# The other tool returns the ReviseAnswer for the Revisor.
# the "from_function" call turns a function into a tool
execute_tools = ToolNode(
    [
        StructuredTool.from_function(run_queries, name=AnswerQuestion.__name__),
        StructuredTool.from_function(run_queries, name=ReviseAnswer.__name__),
    ]
)