# Databricks notebook source
# MAGIC %md
# MAGIC # Preprocess and Index PDFs with Vector Search

# COMMAND ----------

# MAGIC %md
# MAGIC Use DBR 16.4 ML or above

# COMMAND ----------

# MAGIC %pip install databricks-vectorsearch==0.56
# MAGIC
# MAGIC dbutils.library.restartPython()

# COMMAND ----------

# MAGIC %run ./config

# COMMAND ----------

from pyspark.sql.functions import *
from pyspark.sql.types import *

# COMMAND ----------

# DBTITLE 1,Our pdf or docx files are available in our Volume (or DBFS)
# List our raw PDF docs
volume_folder = volume_path = f"/Volumes/{catalog}/{schema}/ut_docs"
display(dbutils.fs.ls(volume_folder))

# COMMAND ----------

# DBTITLE 1,ai_parse_document
df = (
    spark.read.format("binaryFile")
    .load(volume_path)
    .select(col("path"), expr("ai_parse_document(content)").alias("parsed"))
    .withColumn("parsed_json", parse_json(col("parsed").cast("string")))
    .selectExpr(
        "path",
        "parsed_json:document:pages",
        "parsed_json:document:elements",
        "parsed_json:corrupted_data",
        "parsed_json:error_status",
        "parsed_json:metadata",
    )
    .orderBy('path')
)

display(df)

# COMMAND ----------

df = df.withColumn("elements_str", col("elements").cast("string"))

# Define the schema for a single element
element_schema = StructType([
    StructField("id", IntegerType(), nullable=True),
    StructField("type", StringType(), nullable=True),
    StructField("content", StringType(), nullable=True),
    StructField("page_id", IntegerType(), nullable=True)
])

# Parse elements_str into an Array of Structs
df_parsed = df.withColumn(
    "elements_arr",
    from_json(col("elements_str"), ArrayType(element_schema))
)

pdf_text_df = df_parsed.withColumn(
    "pdf_content",
    expr("concat_ws(' ', transform(elements_arr, x -> x.content))")
).drop("elements_str", "elements_arr")

display(pdf_text_df)

# COMMAND ----------

def extract_file_name(path):
    return path.split('/')[-1].replace('.pdf', '')

extract_file_name_udf = udf(extract_file_name, StringType())

pdf_text_df = pdf_text_df.withColumn("ut_id", extract_file_name_udf("path"))

# COMMAND ----------

# DBTITLE 1,Add a summary column
from pyspark.sql.functions import pandas_udf, col
from pyspark.sql.types import StringType
import pandas as pd

@pandas_udf(StringType())
def summarize_text(contents: pd.Series) -> pd.Series:
    import mlflow.deployments
    deploy_client = mlflow.deployments.get_deploy_client("databricks")

    def summarize(content):
        chat_response = deploy_client.predict(
            endpoint="databricks-meta-llama-3-1-8b-instruct",
            inputs={
                "messages": [
                    {
                        "role": "user",
                        "content": f"Summarize the following text as a single paragraph without providing any additional text: {content}"
                    }
                ],
                "temperature": 0.0,
                "max_tokens": 400
            }
        )

        return chat_response['choices'][0]['message']['content'].replace('\n', '').replace("\\'", "'")

    return contents.apply(summarize)

# Add summary column to pdf_text_df
pdf_text_summary_df = pdf_text_df.withColumn("summary", summarize_text(col("pdf_content")))

display(pdf_text_summary_df)

# COMMAND ----------

from pyspark.sql.functions import monotonically_increasing_id, col, concat_ws, lit, when, col

# Add a column with a unique identifier
combined_df = pdf_text_summary_df.withColumn("id", monotonically_increasing_id())

# Step 3: Add an additional column with combined information
processed_df = combined_df.withColumn("combined_info", concat_ws("\n",
    concat_ws(": ", lit("UT ID"), col("ut_id")),
    concat_ws(": ", lit("Summary"), col("summary"))
))

# Drop all columns of type 'variant' before saving
variant_cols = [field.name for field in processed_df.schema.fields if field.dataType.typeName() == 'variant']
if variant_cols:
    processed_df = processed_df.drop(*variant_cols)

processed_df.write.mode('overwrite').saveAsTable(f"{catalog}.{schema}.ut_pdf_docs")

display(processed_df)

# COMMAND ----------

# MAGIC %sql
# MAGIC ALTER TABLE cg_dbdemos.rm_agent_v2.ut_pdf_docs SET TBLPROPERTIES ('delta.columnMapping.mode' = 'name');
# MAGIC
# MAGIC ALTER TABLE cg_dbdemos.rm_agent_v2.ut_pdf_docs DROP COLUMN pages;
# MAGIC ALTER TABLE cg_dbdemos.rm_agent_v2.ut_pdf_docs DROP COLUMN elements;
# MAGIC ALTER TABLE cg_dbdemos.rm_agent_v2.ut_pdf_docs DROP COLUMN corrupted_data;
# MAGIC ALTER TABLE cg_dbdemos.rm_agent_v2.ut_pdf_docs DROP COLUMN error_status;
# MAGIC ALTER TABLE cg_dbdemos.rm_agent_v2.ut_pdf_docs DROP COLUMN metadata;

# COMMAND ----------

# DBTITLE 1,Enable Change DataFeed
spark.sql(f"ALTER TABLE {catalog}.{schema}.ut_pdf_docs SET TBLPROPERTIES (delta.enableChangeDataFeed = true)")

# COMMAND ----------

from databricks.vector_search.client import VectorSearchClient
from databricks.sdk import WorkspaceClient
import databricks.sdk.service.catalog as c

vsc = VectorSearchClient()

#The table we'd like to index
source_table_fullname = f"{catalog}.{schema}.ut_pdf_docs"
# Where we want to store our index
vs_index_fullname = f"{catalog}.{schema}.ut_pdf_docs_vs_index"

# COMMAND ----------

import time

def endpoint_exists(vsc, vs_endpoint_name):
  try:
    return vs_endpoint_name in [e['name'] for e in vsc.list_endpoints().get('endpoints', [])]
  except Exception as e:
    #Temp fix for potential REQUEST_LIMIT_EXCEEDED issue
    if "REQUEST_LIMIT_EXCEEDED" in str(e):
      print("WARN: couldn't get endpoint status due to REQUEST_LIMIT_EXCEEDED error. The demo will consider it exists")
      return True
    else:
      raise e

def wait_for_vs_endpoint_to_be_ready(vsc, vs_endpoint_name):
  for i in range(180):
    try:
      endpoint = vsc.get_endpoint(vs_endpoint_name)
    except Exception as e:
      #Temp fix for potential REQUEST_LIMIT_EXCEEDED issue
      if "REQUEST_LIMIT_EXCEEDED" in str(e):
        print("WARN: couldn't get endpoint status due to REQUEST_LIMIT_EXCEEDED error. Please manually check your endpoint status")
        return
      else:
        raise e
    status = endpoint.get("endpoint_status", endpoint.get("status"))["state"].upper()
    if "ONLINE" in status:
      return endpoint
    elif "PROVISIONING" in status or i <6:
      if i % 20 == 0: 
        print(f"Waiting for endpoint to be ready, this can take a few min... {endpoint}")
      time.sleep(10)
    else:
      raise Exception(f'''Error with the endpoint {vs_endpoint_name}. - this shouldn't happen: {endpoint}.\n Please delete it and re-run the previous cell: vsc.delete_endpoint("{vs_endpoint_name}")''')
  raise Exception(f"Timeout, your endpoint isn't ready yet: {vsc.get_endpoint(vs_endpoint_name)}")

# COMMAND ----------

# DBTITLE 1,Creating the Vector Search endpoint
if not endpoint_exists(vsc, VECTOR_SEARCH_ENDPOINT_NAME):
    vsc.create_endpoint(name=VECTOR_SEARCH_ENDPOINT_NAME, endpoint_type="STANDARD")


wait_for_vs_endpoint_to_be_ready(vsc, VECTOR_SEARCH_ENDPOINT_NAME)
print(f"Endpoint named {VECTOR_SEARCH_ENDPOINT_NAME} is ready.")

# COMMAND ----------

def index_exists(vsc, endpoint_name, index_full_name):
    try:
        vsc.get_index(endpoint_name, index_full_name).describe()
        return True
    except Exception as e:
        if 'RESOURCE_DOES_NOT_EXIST' not in str(e):
            print(f'Unexpected error describing the index. This could be a permission issue.')
            raise e
    return False
    
def wait_for_index_to_be_ready(vsc, vs_endpoint_name, index_name):
  for i in range(180):
    idx = vsc.get_index(vs_endpoint_name, index_name).describe()
    index_status = idx.get('status', idx.get('index_status', {}))
    status = index_status.get('detailed_state', index_status.get('status', 'UNKNOWN')).upper()
    url = index_status.get('index_url', index_status.get('url', 'UNKNOWN'))
    if "ONLINE" in status:
      return
    if "UNKNOWN" in status:
      print(f"Can't get the status - will assume index is ready {idx} - url: {url}")
      return
    elif "PROVISIONING" in status:
      if i % 40 == 0: print(f"Waiting for index to be ready, this can take a few min... {index_status} - pipeline url:{url}")
      time.sleep(10)
    else:
        raise Exception(f'''Error with the index - this shouldn't happen. DLT pipeline might have been killed.\n Please delete it and re-run the previous cell: vsc.delete_index("{index_name}, {vs_endpoint_name}") \nIndex details: {idx}''')
  raise Exception(f"Timeout, your index isn't ready yet: {vsc.get_index(index_name, vs_endpoint_name)}")

def wait_for_model_serving_endpoint_to_be_ready(ep_name):
    from databricks.sdk import WorkspaceClient
    from databricks.sdk.service.serving import EndpointStateReady, EndpointStateConfigUpdate
    import time

    # TODO make the endpoint name as a param
    # Wait for it to be ready
    w = WorkspaceClient()
    state = ""
    for i in range(200):
        state = w.serving_endpoints.get(ep_name).state
        if state.config_update == EndpointStateConfigUpdate.IN_PROGRESS:
            if i % 40 == 0:
                print(f"Waiting for endpoint to deploy {ep_name}. Current state: {state}")
            time.sleep(10)
        elif state.ready == EndpointStateReady.READY:
          print('endpoint ready.')
          return
        else:
          break
    raise Exception(f"Couldn't start the endpoint, timeout, please check your endpoint for more details: {state}")

# COMMAND ----------

# DBTITLE 1,Create the managed vector search using our endpoint
if not index_exists(vsc, VECTOR_SEARCH_ENDPOINT_NAME, vs_index_fullname):
  print(f"Creating index {vs_index_fullname} on endpoint {VECTOR_SEARCH_ENDPOINT_NAME}...")
  try:
    vsc.create_delta_sync_index(
      endpoint_name=VECTOR_SEARCH_ENDPOINT_NAME,
      index_name=vs_index_fullname,
      source_table_name=source_table_fullname,
      pipeline_type="TRIGGERED",
      primary_key="id",
      embedding_source_column='combined_info', #The column containing our text
      embedding_model_endpoint_name='databricks-gte-large-en' #The embedding endpoint used to create the embeddings
    )
  except Exception as e:
    #display_quota_error(e, VECTOR_SEARCH_ENDPOINT_NAME)
    raise e
  #Let's wait for the index to be ready and all our embeddings to be created and indexed
  wait_for_index_to_be_ready(vsc, VECTOR_SEARCH_ENDPOINT_NAME, vs_index_fullname)
else:
  #Trigger a sync to update our vs content with the new data saved in the table
  wait_for_index_to_be_ready(vsc, VECTOR_SEARCH_ENDPOINT_NAME, vs_index_fullname)
  vsc.get_index(VECTOR_SEARCH_ENDPOINT_NAME, vs_index_fullname).sync()

print(f"index {vs_index_fullname} on table {source_table_fullname} is ready")

# COMMAND ----------

question = "Describe Small Cap Growth Fund"

results = vsc.get_index(VECTOR_SEARCH_ENDPOINT_NAME, vs_index_fullname).similarity_search(
  query_text=question,
  columns=["ut_id", "summary"],
  num_results=1)
docs = results.get('result', {}).get('data_array', [])
docs
