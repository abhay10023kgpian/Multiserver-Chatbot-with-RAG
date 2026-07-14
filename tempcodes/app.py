print("working1")

import os

from dotenv import load_dotenv
from langchain_aws import ChatBedrockConverse
from langchain_core.prompts import PromptTemplate

load_dotenv()

# Load environment variables
AWS_REGION = os.getenv("AWS_REGION", "us-east-1")

BEDROCK_MODEL_ID = os.getenv(
    "BEDROCK_MODEL_ID",
    "global.anthropic.claude-opus-4-6-v1"
)

# Initialize Bedrock model
model = ChatBedrockConverse(
    model=BEDROCK_MODEL_ID,
    region_name=AWS_REGION,
    temperature=0,
)

# Prompt template
prompt = PromptTemplate(
    template="for the given {name}",
    input_variables=["name"]
)

# Create prompt
promptmade = prompt.invoke({"name": "xy"})

# Invoke model
result = model.invoke(promptmade)

# Print response
print(result.content)