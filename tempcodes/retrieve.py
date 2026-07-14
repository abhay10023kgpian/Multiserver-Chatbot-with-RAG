import os
from dotenv import load_dotenv
import httpx
from langchain_openai import AzureOpenAIEmbeddings
from langchain_chroma import Chroma
from fastmcp import FastMCP
from langchain_openai import AzureChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
# from langchain_core.retrievers import re
# Load environment variables
load_dotenv()

# Constants
CHROMA_DIR = "./chroma_db"
COLLECTION_NAME = "rag_text_collection"

EMBEDDING_DEPLOYMENT = os.getenv("AZURE_EMBEDDING_DEPLOYMENT", "text-embedding-3-small")
CHAT_DEPLOYMENT = os.getenv("AZURE_CHAT_DEPLOYMENT", "gpt-4o")
EMBEDDING_API_VERSION = os.getenv("AZURE_EMBEDDING_API_VERSION", "2024-02-01")
CHAT_API_VERSION = os.getenv("AZURE_CHAT_API_VERSION", "2024-12-01-preview")

mcp = FastMCP("physics solver")
# Azure embedding model
@mcp.tool()
def physics_solver(query:str):
    embedding_model = AzureOpenAIEmbeddings(
        azure_deployment=EMBEDDING_DEPLOYMENT,
        azure_endpoint=os.getenv("AZURE_ENDPOINT"),
        api_key=os.getenv("AZURE_OPENAI_API_KEY"),
        api_version=EMBEDDING_API_VERSION,
        tiktoken_enabled=True,
        check_embedding_ctx_length=False,
        http_client=httpx.Client(verify=False)
    )

    # Load existing Chroma DB
    vector_store = Chroma(
        collection_name=COLLECTION_NAME,
        embedding_function=embedding_model,
        persist_directory=CHROMA_DIR
    )

    # Query
    # query = "acceleration of bodies under constant force and velocity relations"

    # Similarity searc
    results = vector_store.similarity_search(query, k=1)
    # retriever = 
    content = [""]
    # Print results
    print("\nTop matching documents:\n")

    for i, doc in enumerate(results, start=1):
        content.extend(doc)

    model = AzureChatOpenAI(
        azure_deployment=CHAT_DEPLOYMENT,
        api_version=CHAT_API_VERSION,
        azure_endpoint=os.getenv("AZURE_ENDPOINT"),
        http_client=httpx.Client(verify=False)
    )

    prompt = PromptTemplate(
        template="""you are a teaching assisstant which replies according striclty from content given as 'content' = '{content}', if the query's intendend answer does not exist in 'content' then simply tell that answer is not in the stored document, and dont tell anything outside the 'content', the query asked by the user is'{query}', so answer structure you answer user-friendly and easy to understand""",
        input_variables=["query", "content"]
    )

    parser = StrOutputParser()
    chain = prompt | model | parser

    result = chain.invoke({"query":query, "content": content})

    return result

if __name__ == "__main__":
    mcp.run()
