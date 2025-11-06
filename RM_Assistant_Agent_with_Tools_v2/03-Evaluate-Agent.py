# Databricks notebook source
# MAGIC %md ## Install required packages
# MAGIC

# COMMAND ----------

# MAGIC %pip install --upgrade 'mlflow[databricks]>=3.1.0' openai 'databricks-connect==16.4.0' openpyxl
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %md ## Load evaluation data

# COMMAND ----------

from mlflow.genai.scorers import *
import mlflow.genai

# Define evaluation scorers
scorers = [
    RelevanceToQuery(),
    Safety(),
    Guidelines(
        guidelines="Responses must be factually similar, wording may differ.",
        name="Similarity",
    )
]

# COMMAND ----------

# MAGIC %md ## Run evaluation

# COMMAND ----------

import os
import mlflow

import requests
import json
import re
import ast
from pyspark.sql.types import StructType, StructField, StringType, IntegerType

db_token = dbutils.secrets.get(scope="nuwan_hf", key="petco")
url = 'https://e2-demo-field-eng.cloud.databricks.com/serving-endpoints/ka-487807fb-endpoint/invocations'
headers = {'Authorization': f'Bearer {db_token}', 'Content-Type': 'application/json'}

@mlflow.trace
def score_agent(query):
    # query is a string
    print(query)
    payload = {"input": [{"role": "user", "content": query}]}
    data_json = json.dumps(payload, allow_nan=True)
    response = requests.request(method='POST', headers=headers, url=url, data=data_json)
    if response.status_code != 200:
        raise Exception(f'Request failed with status {response.status_code}, {response.text}')
        return ""
    else:
        outer = json.loads(response.content.decode("utf-8"))
        # Adjust response parsing if needed
        if isinstance(outer, dict) and "predictions" in outer:
            content = outer["predictions"][0]
        elif isinstance(outer, list):
            content = outer[0]
        else:
            content = outer
        return content

# COMMAND ----------

# MAGIC %md ## Review the results
# MAGIC
# MAGIC You can review the results in the interactive cell output, or in the MLflow Experiment UI. To open the Experiment UI, click the link in the cell results (shown below), or click **Experiments** in the left sidebar.

# COMMAND ----------

from pyspark.sql import functions as F
from pyspark.sql import types as T
from mlflow.genai import datasets, evaluate, scorers
from mlflow.genai.scorers import (
    RetrievalGroundedness,
    RelevanceToQuery,
    Safety,
    Guidelines,
)

sdf_struct = (
    spark.table(f"cg_dbdemos.rm_agent_v2.agent_eval_dataset")
    .select(
        F.col("inputs").alias("question"),
        F.col("expectations").alias("answer")
    )
)
# 1) Extract the first input's content
df_parsed = (
    sdf_struct
    .withColumn("query", F.get_json_object(F.col("question"), "$.request.input[0].content"))
    .select("query", "answer")
)

# 2) Build eval_data
eval_data = [
    {
        "inputs": {"query": row.query},
        "expectations": {"expected_response": row.answer}
    }
    for row in df_parsed.collect()
]

evaluate(
  data=eval_data,
  predict_fn=score_agent,
  scorers=[RelevanceToQuery(), Safety(), Guidelines(guidelines="Responses must be factually similar, wording may differ.", name="Similarity")]
)
