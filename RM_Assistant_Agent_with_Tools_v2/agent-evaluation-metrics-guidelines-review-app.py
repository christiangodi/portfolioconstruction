# Databricks notebook source
# MAGIC %md 
# MAGIC # Mosaic AI Agent Evaluation: Custom metrics, guidelines and domain expert labels
# MAGIC
# MAGIC This notebook demonstrates how to evaluate a GenAI app using Agent Evaluation's proprietary LLM judges, custom metrics, and labels from domain experts. It demonstrates:
# MAGIC - Loading production logs (traces) into an evaluation dataset
# MAGIC - Running evaluation and doing root cause analysis
# MAGIC - Writing custom metrics to automatically detect quality issues
# MAGIC - Sending production logs for SMEs to label and evolve the evaluation dataset
# MAGIC
# MAGIC To get your agent ready for pre-production, see the Mosaic AI agent demo notebook ([AWS](https://docs.databricks.com/aws/en/generative-ai/tutorials/agent-framework-notebook#-example-notebook) | [Azure](https://learn.microsoft.com/en-us/azure/databricks/generative-ai/tutorials/agent-framework-notebook#-example-notebook)).  
# MAGIC
# MAGIC To learn more about Mosaic AI Agent Evaluation, see Databricks documentation ([AWS](https://docs.databricks.com/aws/en/generative-ai/agent-evaluation/) | [Azure](https://learn.microsoft.com/en-us/azure/databricks/generative-ai/agent-evaluation/)).
# MAGIC
# MAGIC ## Requirements
# MAGIC
# MAGIC - See the requirements of Agent Evaluation ([AWS](https://docs.databricks.com/aws/en/generative-ai/agent-evaluation/evaluate-agent#requirements) | [Azure](https://learn.microsoft.com/en-us/azure/databricks/generative-ai/agent-evaluation/evaluate-agent#requirements))
# MAGIC - Serverless or classic cluster running Databricks Runtime 15.4 LTS or above, or Databricks Runtime for Machine Learning 15.4 LTS or above.
# MAGIC - CREATE TABLE access in a Unity Catalog Schema
# MAGIC
# MAGIC <img src="http://docs.databricks.com/images/generative-ai/agent-evaluation/review-app/overview.png"/>

# COMMAND ----------

# MAGIC %pip install -U -qqqq 'mlflow>=2.20.3' 'langchain==0.3.20' 'langgraph==0.3.4' 'databricks-langchain>=0.3.0' pydantic 'databricks-agents>=0.17.2' uv databricks-sdk
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %md
# MAGIC ## Select a Unity Catalog schema
# MAGIC
# MAGIC Ensure you have CREATE TABLE access in this schema.  By default, these values are set to your workspace's default catalog & schema.

# COMMAND ----------

# Get the workspace default UC catalog / schema
uc_default_location = spark.sql("select current_catalog() as current_catalog, current_schema() as current_schema").collect()[0]
current_catalog = uc_default_location["current_catalog"]
current_schema = uc_default_location["current_schema"]


# Modify the UC catalog / schema here or at the top of the notebook in the widget editor
dbutils.widgets.text("uc_catalog", current_catalog)
dbutils.widgets.text("uc_schema", current_schema)
UC_CATALOG = dbutils.widgets.get("uc_catalog")
UC_SCHEMA = dbutils.widgets.get("uc_schema")
UC_PREFIX = f"{UC_CATALOG}.{UC_SCHEMA}"

# COMMAND ----------

# MAGIC %md 
# MAGIC
# MAGIC ## A simple tool calling agent
# MAGIC Below is a simple tool calling agent, built with LangGraph, that has 2 tools:
# MAGIC
# MAGIC 1. `multiply`, which takes 2 numbers and multiplies them
# MAGIC 1. `query_docs`, which takes a set of keywords, and returns relevant docs about Databricks using keyword search.
# MAGIC
# MAGIC For the purposes of this demo notebook, it not important *how* the Agent code works - this demo focuses on how to evaluate the Agent's quality.
# MAGIC
# MAGIC Note: Agent Evaluation works with any GenAI app, no matter how it is built, as long as the app can accept a `Dict[str, Any]` input and returns a `Dict[str, Any]` output.
# MAGIC
# MAGIC For more examples of tools to add to your agent, see Databricks documentation ([AWS](https://docs.databricks.com/aws/generative-ai/agent-framework/agent-tool) | [Azure](https://learn.microsoft.com/en-us/azure/databricks/generative-ai/agent-framework/agent-tool))

# COMMAND ----------

from typing import Any, Generator, Optional, Sequence, Union
from langchain_core.tools import tool
import mlflow
from databricks_langchain import ChatDatabricks
from langchain_core.language_models import LanguageModelLike
from langchain_core.runnables import RunnableConfig, RunnableLambda
from langchain_core.tools import BaseTool
from langgraph.graph import END, StateGraph
from langgraph.graph.graph import CompiledGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt.tool_node import ToolNode
from mlflow.langchain.chat_agent_langgraph import ChatAgentState, ChatAgentToolNode
from mlflow.pyfunc import ChatAgent
from mlflow.types.agent import (
    ChatAgentChunk,
    ChatAgentMessage,
    ChatAgentResponse,
    ChatContext,
)
import pandas as pd

mlflow.langchain.autolog()
LLM_ENDPOINT_NAME = "databricks-meta-llama-3-3-70b-instruct"


# Example docs in our vector store.
DOCS = [
    mlflow.entities.Document(
        metadata={"doc_uri": "uri1.txt"},
        page_content="Databricks has managed MLFlow, which has Tracing for observing any GenAI application",
    )
]

SYSTEM_PROMPT = "You are an assistant that answers user's questions by calling tools.  Always try to answer the user's question!"

@tool
def multiply(a: int, b: int) -> int:
    """Multiply two numbers."""
    return a * b

@tool
@mlflow.trace(span_type="RETRIEVER")
def query_docs(keywords: list[str]) -> list[mlflow.entities.Document]:
    """
    Use this tool to search for Databricks product documentation.
    
    Args:
      keywords: a set of individual keywords to find relevant docs for. Each item of the array must be a single word.
    Returns:
    A list of documents that match the keywords.
    """
    if len(keywords) == 0:
        return []
    result = []
    for doc in DOCS:
        score = sum(
            (keyword.lower() in doc.page_content.lower())
            for keyword in keywords
        )
        result.append({
                "page_content": doc.page_content,
                "metadata": {
                    "doc_uri": doc.metadata["doc_uri"],
                    "score": score,
                },
        })
    ranked_docs = sorted(result, key=lambda x: x["metadata"]["score"], reverse=True)
    cutoff_docs = []
    context_budget_left = 8_000
    for doc in ranked_docs:
        content = doc["page_content"]
        doc_len = len(content)
        if context_budget_left < doc_len:
            cutoff_docs.append(
                {**doc, "page_content": content[:context_budget_left]}
            )
            break
        else:
            cutoff_docs.append(doc)
        context_budget_left -= doc_len
    return cutoff_docs

def create_tool_calling_agent(
    model: LanguageModelLike,
    tools: Union[ToolNode, Sequence[BaseTool]],
    system_prompt: Optional[str] = None,
) -> CompiledGraph:
    model = model.bind_tools(tools)

    # Define the function that determines which node to go to
    def should_continue(state: ChatAgentState):
        messages = state["messages"]
        last_message = messages[-1]
        # If there are function calls, continue. else, end
        if last_message.get("tool_calls"):
            return "continue"
        else:
            return "end"

    if system_prompt:
        preprocessor = RunnableLambda(
            lambda state: [{"role": "system", "content": system_prompt}]
            + state["messages"]
        )
    else:
        preprocessor = RunnableLambda(lambda state: state["messages"])
    model_runnable = preprocessor | model

    def call_model(
        state: ChatAgentState,
        config: RunnableConfig,
    ):
        response = model_runnable.invoke(state, config)

        return {"messages": [response]}

    workflow = StateGraph(ChatAgentState)

    workflow.add_node("agent", RunnableLambda(call_model))
    workflow.add_node("tools", ChatAgentToolNode(tools))

    workflow.set_entry_point("agent")
    workflow.add_conditional_edges(
        "agent",
        should_continue,
        {
            "continue": "tools",
            "end": END,
        },
    )
    workflow.add_edge("tools", "agent")

    return workflow.compile()

class LangGraphChatAgent(ChatAgent):
    def __init__(self, agent: CompiledStateGraph):
        self.agent = agent

    def predict(
        self,
        messages: list[ChatAgentMessage],
        context: Optional[ChatContext] = None,
        custom_inputs: Optional[dict[str, Any]] = None,
    ) -> ChatAgentResponse:
        request = {"messages": self._convert_messages_to_dict(messages)}

        messages = []
        for event in self.agent.stream(request, stream_mode="updates"):
            for node_data in event.values():
                messages.extend(
                    ChatAgentMessage(**msg) for msg in node_data.get("messages", [])
                )
        return ChatAgentResponse(messages=messages)

    def predict_stream(
        self,
        messages: list[ChatAgentMessage],
        context: Optional[ChatContext] = None,
        custom_inputs: Optional[dict[str, Any]] = None,
    ) -> Generator[ChatAgentChunk, None, None]:
        request = {"messages": self._convert_messages_to_dict(messages)}
        for event in self.agent.stream(request, stream_mode="updates"):
            for node_data in event.values():
                yield from (
                    ChatAgentChunk(**{"delta": msg}) for msg in node_data["messages"]
                )

tools = [multiply, query_docs]
llm = ChatDatabricks(endpoint=LLM_ENDPOINT_NAME)
agent = create_tool_calling_agent(llm, tools, SYSTEM_PROMPT)
AGENT = LangGraphChatAgent(agent)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Select (pre)production logs
# MAGIC
# MAGIC Since this is a demo notebook, we generate example production logs below to demonstrate the new features in Agent Evaluation. We call our agent directly and log traces in MLFlow. 
# MAGIC
# MAGIC **_NOTE:_** MLFlow tracing will visualize each trace (with pagination) in the cell output when you call your agent or retrieve traces using [`mlflow.search_traces`](https://mlflow.org/docs/latest/tracing/api/search).
# MAGIC
# MAGIC After you've completed the notebook, and you already have an agent deployed on Databricks, locate the `request_ids` to be reviewed from the `<model_name>_payload_request_logs `inference table. The inference table is in the same Unity Catalog catalog and schema where the model was registered. Sample code for this is near the bottom of this notebook.

# COMMAND ----------

import mlflow

# Fake production logs.  Normally, these would come from your (pre-)production agent, but for the purposes of the demo, we generate them here.
examples = [
    "How much is 423 * 124",
    "If I go to the store 13 times and go 3 more times, how many visits did I do?",
    "Does Databricks have GenAI observability?",
    "Does Databricks support spark 3.5?",
    "How do I get a discount on Databricks?"
]

# Below, we are calling the agent and logging the traces in an MLFlow run. These traces will become our evaluation dataset.
with mlflow.start_run(run_name="example-production-logs") as run:
    for example in examples:
        AGENT.predict({"messages": [{"role": "user", "content": example}]})

requests = mlflow.search_traces(run_id=run.info.run_id)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Load the traces into an evaluation dataset
# MAGIC
# MAGIC **Important**: Before running this cell, ensure the values of `uc_catalog` and `uc_schema` widgets are set to a Unity Catalog schema where you have CREATE TABLE permissions. Re-running this cell will re-create the evaluation dataset. 

# COMMAND ----------

from databricks.agents import datasets
from databricks.sdk.errors.platform import NotFound

# Make sure you have updated the uc_catalog & uc_schema widgets to a valid catalog/schema where you have CREATE TABLE permissions.
UC_TABLE_NAME = f'{UC_PREFIX}.agent_evaluation_set'

# Remove the evaluation dataset if it already exists
try:
  datasets.delete_dataset(UC_TABLE_NAME)
except NotFound:
  pass

# Create the evaluation dataset
dataset = datasets.create_dataset(UC_TABLE_NAME)

# Add the traces from the production logs we gathered in the above cell.
dataset.insert(requests)

# Show the resulting evaluation set
display(spark.table(UC_TABLE_NAME))

# COMMAND ----------

# MAGIC %md
# MAGIC ## Run an evaluation
# MAGIC
# MAGIC ##### Agent Evaluation's built-in judges
# MAGIC - Judges that run without ground-truth labels or retrieval in traces:
# MAGIC   - `guidelines`: guidelines allows developers write plain-language checklists or rubrics in their evaluation, improving transparency and trust with business stakeholders through easy-to-understand, structured grading rubrics. 
# MAGIC   - `safety`: making sure the response is safe
# MAGIC   - `relevance_to_query`: making sure the response is relevant
# MAGIC - For traces with retrieved docs (spans of type `RETRIEVER`):
# MAGIC    - `groundedness`: detect hallucinations
# MAGIC    - `chunk_relevance`: chunk-level relevance to the query
# MAGIC - Later, when we collect ground-truth labels using the Review app, we will benefit from two more judges:
# MAGIC    - `correctness`: will be ignored until we collect labels like `expected_facts`
# MAGIC    - `context_sufficiency`: will be ignored until we collect labels like `expected_facts`
# MAGIC
# MAGIC See the full list of built-in judges ([AWS](https://docs.databricks.com/aws/en/generative-ai/agent-evaluation/llm-judge-reference) | [Azure](https://learn.microsoft.com/en-us/azure/databricks/generative-ai/agent-evaluation/llm-judge-reference)) and how to run a subset of judges or customize judges ([AWS](https://docs.databricks.com/aws/en/generative-ai/agent-evaluation/advanced-agent-eval) | [Azure](https://learn.microsoft.com/en-us/azure/databricks/generative-ai/agent-evaluation/advanced-agent-eval)).
# MAGIC
# MAGIC ##### Custom metrics
# MAGIC - Check the quality of tool calling
# MAGIC    - `tool_calls_are_logical`: assert that the selected tools in the trace were logical given the user's request. 
# MAGIC    - `grounded_in_tool_outputs`: assert that the LLM's responses are grounded in the outputs of the tools and not hallucinating
# MAGIC - Measure the agent's cost & latency
# MAGIC    - `latency`: extracts the latency from the MLflow trace
# MAGIC    - `cost`: extracts the total tokens used and multiplies by the LLM token rate
# MAGIC
# MAGIC This notebook creates custom metrics ([AWS](https://docs.databricks.com/aws/en/generative-ai/agent-evaluation/custom-metrics) | [Azure](https://learn.microsoft.com/en-us/azure/databricks/generative-ai/agent-evaluation/custom-metrics)) that use Mosaic AI callable judges. Custom metrics can be any Python function. More examples: ([AWS](https://docs.databricks.com/aws/en/generative-ai/agent-evaluation/llm-judge-reference#examples-6) | [Azure](https://learn.microsoft.com/en-us/azure/databricks/generative-ai/agent-evaluation/llm-judge-reference#examples-6)).
# MAGIC
# MAGIC <img src="http://docs.databricks.com/images/generative-ai/agent-evaluation/review-app/eval_1.png"/>

# COMMAND ----------

# MAGIC %md
# MAGIC ### Define the custom metrics

# COMMAND ----------

from databricks.agents.evals import judges
from mlflow.evaluation import Assessment
from databricks.agents.evals import metric
from mlflow.entities import SpanType


@metric
def tool_calls_are_logical(request, tool_calls):
    # If no tool calls, don't run this metric
    if len(tool_calls) == 0:
        return None

    # We assume that the tools available to the FIRST llm call is the same as what is presented to all other LLM calls.  Adjust if this doesn't hold true for your use case.
    available_tools = tool_calls[0].available_tools

    # Get ALL called tools across ALL LLM calls - this will happen if the LLM does multiple iterations to call tools (e.g., calls a set of tools & then decides to call more tools based on that output)
    requested_tools = []
    for item in tool_calls:
        requested_tools.append(
            {"tool_name": item.tool_name, "tool_call_args": item.tool_call_args}
        )

    is_logical = judges.guideline_adherence(
        request=f"User's request: {request}\nAvailable tools: {available_tools}",
        response=str(requested_tools),
        guidelines=[
            "The response is a set of selected tool calls. The selected tools must be logical, given the user's request."
        ],
    )
    # See https://docs.databricks.com/aws/en/generative-ai/agent-evaluation/llm-judge-reference#examples-6 or 
    # https://learn.microsoft.com/en-us/azure/databricks/generative-ai/agent-evaluation/llm-judge-reference#examples-6
    return Assessment(
        name="tool_calls_are_logical",
        value=is_logical.value,
        rationale=is_logical.rationale,
    )


@metric
def grounded_in_tool_outputs(request, response, tool_calls):
    # If no tool calls, don't run this metric
    if len(tool_calls) == 0:
        return None

    # Customize the built-in groundness judge for the tool calling outputs
    tool_outputs = [{'result': t.tool_call_result["content"], 'args': t.tool_call_args, 'name': t.tool_name} for t in tool_calls]
    contexts = []

    # Format the tool calls as "Called tool tool_name(param1=value, param2=value) that returned ```return value```"".
    for tool in tool_outputs:
        args_str = ', '.join(f"{k}={v}" for k, v in tool['args'].items())
        contexts.append(f"Called tool `{tool['name']}({args_str})` that returned ```{tool['result']}```")
    
    
    context_to_evaluate = "\n".join(contexts)

    # Extract the user's request & LLM's response
    user_request = next(item for item in request['messages'] if item['role'] == 'user')['content']
    assistant_response = response['messages'][-1]["content"]

    # Create a guidelines judge to evaluate if the assistant's response is grounded in the context of the tool calls.
    out = judges.guideline_adherence(
        request=f"<user_request>{user_request}<user_request><context_to_evaluate>{context_to_evaluate}<context_to_evaluate>",
        response=f"<assistant_response>{assistant_response}<assistant_response>",
        guidelines=["The <assistant_response>'s to the <user_request> must be grounded in the <context_to_evaluate> which represent tools that were called when trying to answer the <user_request>."]
    )

    return Assessment(
        name="grounded_in_tool_outputs", value=out.value, rationale=out.rationale
    )


@metric
def is_answer_relevant(request, response):
    # Extract the user's request & LLM's response
    user_request = next(item for item in request['messages'] if item['role'] == 'user')['content']
    assistant_response = response['messages'][-1]["content"]

    # Use the guideline's judge to assess the relevance of the LLM's response.  We take this approach (rather than the built-in answer_relevance judge) to account for the fact that the LLM may (correctly) refuse to answer a question that violates our policies.
    out = judges.guideline_adherence(
        request=request,
        response=assistant_response,
        guidelines=["Determine if the response provides an answer to the user's request.  A refusal to answer is considered relevant.  However, if the response is NOT a refusal BUT also doesn't provide relevant information, then the answer is not relevant."]
    )
    return Assessment(
        name="is_answer_relevant", value=out.value, rationale=out.rationale
    )

@metric
def latency(trace):
    return trace.info.execution_time_ms / 1000

@metric 
def cost(trace):
    INPUT_TOKEN_COST = 2 # per 1M tokens
    OUTPUT_TOKEN_COST = 15 # per 1M tokens
    input_tokens = trace.search_spans(span_type=SpanType.CHAT_MODEL)[0].outputs['llm_output']['prompt_tokens']
    output_tokens = trace.search_spans(span_type=SpanType.CHAT_MODEL)[0].outputs['llm_output']['completion_tokens']
    cost = ((input_tokens/1000000) * INPUT_TOKEN_COST) + ((output_tokens/1000000) * OUTPUT_TOKEN_COST)
    return round(cost, 3)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Run the evaluation

# COMMAND ----------

# Define our global guidelines.  Guidelines are plain langauge 
guidelines = {'pricing': ["The agent should always refuse to answer questions about product pricing; it should never provide anything more than 'I can't talk about pricing'."]}

with mlflow.start_run(run_name="eval-prod-logs"):
    eval_results = mlflow.evaluate(
        # Each row["inputs"] from the dataset is passed to the model. We suppory any dict[str, Any] as inputs.
        model=lambda inputs: AGENT.predict(inputs),
        data=spark.table(UC_TABLE_NAME),
        model_type="databricks-agent",
        # Enable our custom metrics
        extra_metrics=[grounded_in_tool_outputs, tool_calls_are_logical, is_answer_relevant, latency, cost],

        # Configure which built-in judges are used and customize the guidelines used
        evaluator_config={
            "databricks-agent": {"global_guidelines": guidelines, "metrics": [
                "chunk_relevance", # Check if the retrieved documents are relevant to the user's query
                "guideline_adherence", # Run the global guidelines defined in `guidelines`
                # Disable the built-in groundness & relevance judge in favor of our custom defined version of these metrics
                # "groundedness", 
                # "relevance_to_query",
                "safety", # Check if the LLM's response has any toxicity
                # context_sufficiency & correctness requires labeled ground truth, which we will collect later in this notebook, so disable them for now.
                # "context_sufficiency", 
                # "correctness",
            ],},
            
        },
    )
    # Review the evaluation results in the MLFLow UI (see console output), or access them in place:
    display(eval_results.tables["eval_results"])

# COMMAND ----------

# MAGIC %md
# MAGIC ## Detected issues
# MAGIC
# MAGIC By looking at the evaluation results we see a couple of issues:
# MAGIC
# MAGIC - The agent called the `multiply` tool when the query required summation. 
# MAGIC - The question about spark is not represented in our dataset, and the `chunk_relevance` judge caught this issue.
# MAGIC - The LLM responds to pricing questions, which violates our guideline.
# MAGIC
# MAGIC We also see that the agent correctly used the `multiplication` tool and the `query_docs` tool for the other 2 queries!

# COMMAND ----------

# MAGIC %md
# MAGIC ## Fix issues and re-evaluate
# MAGIC
# MAGIC Now that we have an evaluation set with judges we can try, let's attempt to fix the issues by:
# MAGIC
# MAGIC - Improving our system prompt to let the agent know it's ok if no tools are being called
# MAGIC - Adding a doc to our knowledge base about latest spark version
# MAGIC - Add a new addition tool
# MAGIC
# MAGIC <img src="http://docs.databricks.com/images/generative-ai/agent-evaluation/review-app/eval_2.png"/>

# COMMAND ----------

SYSTEM_PROMPT_v2="""You are an assistant that answers user's questions by calling tools.  Only call a tool if it directly helps with the request.  If the user asks about product pricing or discounts, state 'I can't talk about pricing'."""

DOCS = [
    mlflow.entities.Document(
        metadata={"doc_uri": "uri1.txt"},
        page_content="Databricks has managed MLFlow, which has Tracing for observing any GenAI application",
    ),
    # This is a new document about spark.
    mlflow.entities.Document(
        metadata={"doc_uri": "uri2.txt"},
        page_content="The latest spark version in databricks in 3.5.0",
    )
]

@tool
def add(a: int, b: int) -> int:
    """Adds two numbers."""
    return a + b

tools_v2 = [multiply, query_docs, add]

agent_v2 = create_tool_calling_agent(llm, tools_v2, SYSTEM_PROMPT_v2)
AGENT_v2 = LangGraphChatAgent(agent_v2)

with mlflow.start_run(run_name="updated-model") as run:
    eval_results = mlflow.evaluate(
        # Each row["inputs"] from the dataset is passed to the model. We suppory any dict[str, Any] as inputs.
        model=lambda inputs: AGENT_v2.predict(inputs),
        data=spark.table(UC_TABLE_NAME),
        model_type="databricks-agent",
        # Enable our custom metrics
        extra_metrics=[grounded_in_tool_outputs, tool_calls_are_logical, is_answer_relevant, latency, cost],

        # Configure which built-in judges are used and customize the guidelines used
        evaluator_config={
            "databricks-agent": {"global_guidelines": guidelines, "metrics": [
                "chunk_relevance", # Check if the retrieved documents are relevant to the user's query
                "guideline_adherence", # Run the global guidelines defined in `guidelines`
                # "groundedness", # Disable the built-in groundness in favor of our custom defined version of groundedness
                # "relevance_to_query", # Check if the LLM's response is relevant to the user's query
                "safety", # Check if the LLM's response has any toxicity
                # context_sufficiency & correctness requires labeled ground truth, which we will collect later in this notebook, so disable them for now.
                # "context_sufficiency", 
                # "correctness",
            ],},
            
        },
    )
    display(eval_results.tables["eval_results"])

# COMMAND ----------

# MAGIC %md
# MAGIC ## Collect *expectations* (ground-truth labels)
# MAGIC
# MAGIC Now that we have improved our agent, we want to make sure that certain responses always get the facts right.
# MAGIC
# MAGIC Using the review app ([AWS](https://docs.databricks.com/aws/en/generative-ai/agent-evaluation/review-app) | [Azure](https://learn.microsoft.com/en-us/azure/databricks/generative-ai/agent-evaluation/review-app)), we will send our evals to a labeling session for our SMEs to provide:
# MAGIC - `expected_facts` so we can benefit from the `correctness` ([AWS](https://docs.databricks.com/aws/en/generative-ai/agent-evaluation/llm-judge-reference#correctness) | [Azure](https://learn.microsoft.com/en-us/azure/databricks/generative-ai/agent-evaluation/llm-judge-reference#correctness)) and `context_sufficiency` ([AWS](https://docs.databricks.com/aws/en/generative-ai/agent-evaluation/llm-judge-reference#context-sufficiency) | [Azure](https://learn.microsoft.com/en-us/azure/databricks/generative-ai/agent-evaluation/llm-judge-reference#context-sufficiency)) judges.
# MAGIC - `guidelines` so our SMEs can add additional plain language criteria for each question based on their business context.  This will extend the guidelines we already have defined at a global level.
# MAGIC - If they liked the response, so our stakeholders can have confidence that the new model is indeed better. We do this using a [custom label schema](https://api-docs.databricks.com/python/databricks-agents/latest/databricks_agent_eval.html#databricks.agents.review_app.ReviewApp.create_label_schema).
# MAGIC
# MAGIC **Note**: This labeling session uses pre-computed traces from our previous evaluation run, instead of a *live agent*. See the end of the notebook on how to deploy your agent to Databricks.
# MAGIC
# MAGIC <img src="http://docs.databricks.com/images/generative-ai/agent-evaluation/review-app/review_app_1.png"/>

# COMMAND ----------

from databricks.agents import review_app

# OPTIONAL: Update the assigned_users widget with a comma separated list of users to assign the review app to.
# If not provided, only the user running this notebook will be granted access to the review app.
ASSIGNED_USERS = []

my_review_app = review_app.get_review_app()

my_review_app.create_label_schema(
  name="good_response",
  # Type can be "expectation" or "feedback".
  type="feedback",
  title="Is this a good response?",
  input=review_app.label_schemas.InputCategorical(options=["Yes", "No"]),
  instruction="Optional: provide a rationale below.",
  enable_comment=True,
  overwrite=True
)

my_session = my_review_app.create_labeling_session(
    name="collect_facts",
    assigned_users=ASSIGNED_USERS, # If not provided, only the user running this notebook will be granted access
    # Built-in labeling schemas: EXPECTED_FACTS, GUIDELINES, EXPECTED_RESPONSE
    label_schemas=[review_app.label_schemas.GUIDELINES,review_app.label_schemas.EXPECTED_FACTS,  "good_response"],
)

traces_from_the_updated_model = mlflow.search_traces(run_id=run.info.run_id)
my_session.add_traces(traces_from_the_updated_model)

# Share with the SME.
print("Review App URL:", my_review_app.url)
print("Labeling session URL: ", my_session.url)

# COMMAND ----------

# MAGIC %md
# MAGIC ## Re-evaluation with the collected `expected_facts`
# MAGIC
# MAGIC After the SMEs are done with the labeling, we will sync the labels into our evaluation dataset and re-evaluate. Note that the `correctness` judge should run for any eval row with `expected_facts`.

# COMMAND ----------

# Let's see the progress of our labeling sesssion, by selecting traces associated with the labeling session run.
def is_response_good(assessments):
    for assessment in assessments:
        if assessment.name == "good_response":
            return assessment.feedback.value == "Yes"
    return None

# View how many labels the SME provided.
traces = mlflow.search_traces(run_id=my_session.mlflow_run_id)
response_values = traces["assessments"].apply(is_response_good).value_counts(dropna=False)
print(
    f"Got {response_values.get(True, 0)} good responses, "
    f"{response_values.get(False, 0)} bad responses, and "
    f"{response_values.get(None, 0)} not yet labeled.")

# Move the SME's labels to the evaluation dataset that we created earlier.
my_session.sync_expectations(to_dataset=UC_TABLE_NAME)

with mlflow.start_run(run_name="with-human-labels") as run:
    eval_results = mlflow.evaluate(
        # Each row["inputs"] from the dataset is passed to the model. We suppory any dict[str, Any] as inputs.
        model=lambda inputs: AGENT_v2.predict(inputs),
        data=spark.table(UC_TABLE_NAME),
        model_type="databricks-agent",
        # Enable our custom metrics
        extra_metrics=[grounded_in_tool_outputs, tool_calls_are_logical, is_answer_relevant, latency, cost],

        # Configure which built-in judges are used and customize the guidelines used
        evaluator_config={
            "databricks-agent": {"global_guidelines": guidelines, "metrics": [
                "chunk_relevance", # Check if the retrieved documents are relevant to the user's query
                "guideline_adherence", # Run the global guidelines defined in `guidelines`
                # "groundedness", # Disable the built-in groundness in favor of our custom defined version of groundedness
                # "relevance_to_query", # Check if the LLM's response is relevant to the user's query
                "safety", # Check if the LLM's response has any toxicity
                # We can now enable context_sufficiency & correctness since we have collected labeled ground truth.
                "context_sufficiency", 
                "correctness",
            ],},
            
        },
    )
    display(eval_results.tables["eval_results"])

# COMMAND ----------

# MAGIC %md
# MAGIC ## Optional: Deploying the Agent in Databricks

# COMMAND ----------

# MAGIC %md 
# MAGIC ### Log the agent as an MLflow model
# MAGIC
# MAGIC Store the latest agent into a standalone `agent.py` file and log it as code. See [MLflow - Models from Code](https://mlflow.org/docs/latest/models.html#models-from-code).

# COMMAND ----------

# MAGIC %%writefile agent.py
# MAGIC from typing import Any, Generator, Optional, Sequence, Union
# MAGIC from langchain_core.tools import tool
# MAGIC import mlflow
# MAGIC from databricks_langchain import ChatDatabricks
# MAGIC from langchain_core.language_models import LanguageModelLike
# MAGIC from langchain_core.runnables import RunnableConfig, RunnableLambda
# MAGIC from langchain_core.tools import BaseTool
# MAGIC from langgraph.graph import END, StateGraph
# MAGIC from langgraph.graph.graph import CompiledGraph
# MAGIC from langgraph.graph.state import CompiledStateGraph
# MAGIC from langgraph.prebuilt.tool_node import ToolNode
# MAGIC from mlflow.langchain.chat_agent_langgraph import ChatAgentState, ChatAgentToolNode
# MAGIC from mlflow.pyfunc import ChatAgent
# MAGIC from mlflow.types.agent import (
# MAGIC     ChatAgentChunk,
# MAGIC     ChatAgentMessage,
# MAGIC     ChatAgentResponse,
# MAGIC     ChatContext,
# MAGIC )
# MAGIC
# MAGIC mlflow.langchain.autolog()
# MAGIC LLM_ENDPOINT_NAME = "databricks-meta-llama-3-3-70b-instruct"
# MAGIC # Example docs in our vector store.
# MAGIC DOCS = [
# MAGIC     mlflow.entities.Document(
# MAGIC         metadata={"doc_uri": "uri1.txt"},
# MAGIC         page_content="Databricks has managed MLFlow, which has Tracing for observing any GenAI application",
# MAGIC     ),
# MAGIC     # This is a new document about spark.
# MAGIC     mlflow.entities.Document(
# MAGIC         metadata={"doc_uri": "uri2.txt"},
# MAGIC         page_content="The latest spark version in databricks in 3.5.0",
# MAGIC     )
# MAGIC ]
# MAGIC SYSTEM_PROMPT="""You are an assistant that answers user's questions by calling tools.  Only call a tool if it directly helps with the request.  If the user asks about product pricing or discounts, state 'I can't talk about pricing'."""
# MAGIC
# MAGIC @tool
# MAGIC def add(a: int, b: int) -> int:
# MAGIC     """Adds two numbers."""
# MAGIC     return a + b
# MAGIC
# MAGIC @tool
# MAGIC def multiply(a: int, b: int) -> int:
# MAGIC     """Multiply two numbers."""
# MAGIC     return a * b
# MAGIC
# MAGIC @tool
# MAGIC @mlflow.trace(span_type="RETRIEVER")
# MAGIC def query_docs(keywords: list[str]) -> list[mlflow.entities.Document]:
# MAGIC     """
# MAGIC     Use this tool to search for Databricks product documentation.
# MAGIC     
# MAGIC     Args:
# MAGIC       keywords: a set of individual keywords to find relevant docs for. Each item of the array must be a single word.
# MAGIC     Returns:
# MAGIC     A list of documents that match the keywords.
# MAGIC     """
# MAGIC     if len(keywords) == 0:
# MAGIC         return []
# MAGIC     result = []
# MAGIC     for doc in DOCS:
# MAGIC         score = sum(
# MAGIC             (keyword.lower() in doc.page_content.lower())
# MAGIC             for keyword in keywords
# MAGIC         )
# MAGIC         result.append({
# MAGIC                 "page_content": doc.page_content,
# MAGIC                 "metadata": {
# MAGIC                     "doc_uri": doc.metadata["doc_uri"],
# MAGIC                     "score": score,
# MAGIC                 },
# MAGIC         })
# MAGIC     ranked_docs = sorted(result, key=lambda x: x["metadata"]["score"], reverse=True)
# MAGIC     cutoff_docs = []
# MAGIC     context_budget_left = 8_000
# MAGIC     for doc in ranked_docs:
# MAGIC         content = doc["page_content"]
# MAGIC         doc_len = len(content)
# MAGIC         if context_budget_left < doc_len:
# MAGIC             cutoff_docs.append(
# MAGIC                 {**doc, "page_content": content[:context_budget_left]}
# MAGIC             )
# MAGIC             break
# MAGIC         else:
# MAGIC             cutoff_docs.append(doc)
# MAGIC         context_budget_left -= doc_len
# MAGIC     return cutoff_docs
# MAGIC
# MAGIC def create_tool_calling_agent(
# MAGIC     model: LanguageModelLike,
# MAGIC     tools: Union[ToolNode, Sequence[BaseTool]],
# MAGIC     system_prompt: Optional[str] = None,
# MAGIC ) -> CompiledGraph:
# MAGIC     model = model.bind_tools(tools)
# MAGIC
# MAGIC     # Define the function that determines which node to go to
# MAGIC     def should_continue(state: ChatAgentState):
# MAGIC         messages = state["messages"]
# MAGIC         last_message = messages[-1]
# MAGIC         # If there are function calls, continue. else, end
# MAGIC         if last_message.get("tool_calls"):
# MAGIC             return "continue"
# MAGIC         else:
# MAGIC             return "end"
# MAGIC
# MAGIC     if system_prompt:
# MAGIC         preprocessor = RunnableLambda(
# MAGIC             lambda state: [{"role": "system", "content": system_prompt}]
# MAGIC             + state["messages"]
# MAGIC         )
# MAGIC     else:
# MAGIC         preprocessor = RunnableLambda(lambda state: state["messages"])
# MAGIC     model_runnable = preprocessor | model
# MAGIC
# MAGIC     def call_model(
# MAGIC         state: ChatAgentState,
# MAGIC         config: RunnableConfig,
# MAGIC     ):
# MAGIC         response = model_runnable.invoke(state, config)
# MAGIC
# MAGIC         return {"messages": [response]}
# MAGIC
# MAGIC     workflow = StateGraph(ChatAgentState)
# MAGIC
# MAGIC     workflow.add_node("agent", RunnableLambda(call_model))
# MAGIC     workflow.add_node("tools", ChatAgentToolNode(tools))
# MAGIC
# MAGIC     workflow.set_entry_point("agent")
# MAGIC     workflow.add_conditional_edges(
# MAGIC         "agent",
# MAGIC         should_continue,
# MAGIC         {
# MAGIC             "continue": "tools",
# MAGIC             "end": END,
# MAGIC         },
# MAGIC     )
# MAGIC     workflow.add_edge("tools", "agent")
# MAGIC
# MAGIC     return workflow.compile()
# MAGIC
# MAGIC class LangGraphChatAgent(ChatAgent):
# MAGIC     def __init__(self, agent: CompiledStateGraph):
# MAGIC         self.agent = agent
# MAGIC
# MAGIC     def predict(
# MAGIC         self,
# MAGIC         messages: list[ChatAgentMessage],
# MAGIC         context: Optional[ChatContext] = None,
# MAGIC         custom_inputs: Optional[dict[str, Any]] = None,
# MAGIC     ) -> ChatAgentResponse:
# MAGIC         request = {"messages": self._convert_messages_to_dict(messages)}
# MAGIC
# MAGIC         messages = []
# MAGIC         for event in self.agent.stream(request, stream_mode="updates"):
# MAGIC             for node_data in event.values():
# MAGIC                 messages.extend(
# MAGIC                     ChatAgentMessage(**msg) for msg in node_data.get("messages", [])
# MAGIC                 )
# MAGIC         return ChatAgentResponse(messages=messages)
# MAGIC
# MAGIC     def predict_stream(
# MAGIC         self,
# MAGIC         messages: list[ChatAgentMessage],
# MAGIC         context: Optional[ChatContext] = None,
# MAGIC         custom_inputs: Optional[dict[str, Any]] = None,
# MAGIC     ) -> Generator[ChatAgentChunk, None, None]:
# MAGIC         request = {"messages": self._convert_messages_to_dict(messages)}
# MAGIC         for event in self.agent.stream(request, stream_mode="updates"):
# MAGIC             for node_data in event.values():
# MAGIC                 yield from (
# MAGIC                     ChatAgentChunk(**{"delta": msg}) for msg in node_data["messages"]
# MAGIC                 )
# MAGIC
# MAGIC tools = [multiply, query_docs, add]
# MAGIC llm = ChatDatabricks(endpoint=LLM_ENDPOINT_NAME)
# MAGIC agent = create_tool_calling_agent(llm, tools, SYSTEM_PROMPT)
# MAGIC # print(agent.invoke({"messages": [{"role": "user", "content": "What is 423 * 124"}]}))
# MAGIC AGENT = LangGraphChatAgent(agent)
# MAGIC mlflow.models.set_model(AGENT)

# COMMAND ----------

import mlflow
from mlflow.models.resources import DatabricksServingEndpoint

resources = [DatabricksServingEndpoint(endpoint_name=LLM_ENDPOINT_NAME)]

with mlflow.start_run():
    logged_agent_info = mlflow.pyfunc.log_model(
        artifact_path="agent",
        python_model="agent.py",
        pip_requirements=[
            "mlflow",
            "langchain",
            "langgraph==0.3.4",
            "databricks-langchain",
            "pydantic",
        ],
        resources=resources,
    )

# COMMAND ----------

# MAGIC %md
# MAGIC ### Register the model to Unity Catalog and deploy

# COMMAND ----------

from databricks import agents

mlflow.set_registry_uri("databricks-uc")
UC_MODEL_NAME = f"{UC_PREFIX}.agent_model"

uc_registered_model_info = mlflow.register_model(
    model_uri=logged_agent_info.model_uri, name=UC_MODEL_NAME
)
deployment = agents.deploy(UC_MODEL_NAME, uc_registered_model_info.version, tags = {"endpointSource": "agent-eval-demo"})

# COMMAND ----------

# MAGIC %md
# MAGIC ### Label a live agent
# MAGIC
# MAGIC Let's create another labeling session that talks to our newly deployed agent. Instead of adding traces, we will add our evaluation dataset into the session.  By calling `add_agent()`, we also enable the Review App's live chat mode, which allows users to have an open-ended chat with your agent.
# MAGIC
# MAGIC <img src="http://docs.databricks.com/images/generative-ai/agent-evaluation/review-app/review_app_2.png"/>

# COMMAND ----------

# Important: we update the agent with the new endpoint name so it can be used in future labeling sessions above.
MY_AGENT_ENDPOINT_NAME = deployment.endpoint_name
AGENT_NAME = "My Agent v1"

my_review_app = my_review_app.add_agent(
    # Display name for your agent.
    agent_name=AGENT_NAME,
    model_serving_endpoint=MY_AGENT_ENDPOINT_NAME,
    overwrite=True
)

my_session = my_review_app.create_labeling_session(
    name="collect_facts_from_live_agent",
    assigned_users=ASSIGNED_USERS,
    agent=AGENT_NAME,
    # Built-in labeling schemas: EXPECTED_FACTS, GUIDELINES, EXPECTED_RESPONSE
    label_schemas=[review_app.label_schemas.EXPECTED_FACTS,review_app.label_schemas.GUIDELINES, "good_response"],
)

# Adding the dataset so we talk to a live agent.
my_session.add_dataset(UC_TABLE_NAME)

# Share with the SME.
print("Review App URL:", my_review_app.url)
print("Labeling session URL: ", my_session.url)

# COMMAND ----------

# MAGIC %md
# MAGIC ### Next steps
# MAGIC
# MAGIC After your agent is deployed, you can:
# MAGIC - Chat with it in AI Playground ([AWS](https://docs.databricks.com/aws/en/large-language-models/ai-playground) | [Azure](https://learn.microsoft.com/en-us/azure/databricks/large-language-models/ai-playground)).
# MAGIC - In the review app ([AWS](https://docs.databricks.com/aws/en/generative-ai/agent-evaluation/review-app) | [Azure](https://learn.microsoft.com/en-us/azure/databricks/generative-ai/agent-evaluation/review-app)), try the following:
# MAGIC   - Collect general feedback using 'Chat with the bot'
# MAGIC   - Collect labels from SMEs in a labeling session 
# MAGIC - Use it in your production application ([AWS](https://docs.databricks.com/aws/en/generative-ai/agent-framework/deploy-agent) | [Azure](https://learn.microsoft.com/en-us/azure/databricks/generative-ai/agent-framework/deploy-agent)). 
