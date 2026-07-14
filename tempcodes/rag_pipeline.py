import os
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import AzureOpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from dotenv import load_dotenv
load_dotenv()

filepath = 'storage/theory_motion_bodies_rag_testing.txt'
def text_file_loader(filepath) :
    with open(filepath, "r", encoding="utf8" ) as file:
        return file.read()

# print(text_file_loader(filepath))
def text_splitter(texts):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size = 1000,
        chunk_overlap = 50,
        separators=["\n\n", "\n",  ".", ","]
    ) 
    chunks = splitter.split_text(texts)
    return chunks

def main() :
    texts = text_file_loader(filepath)
    chunks = text_splitter(texts)

    return chunks

chunks = main()

CHROMA_DIR = "./chroma_db"
COLLECTION_NAME = "rag_text_collection"

EMBEDDING_DEPLOYMENT = os.getenv("AZURE_EMBEDDING_DEPLOYMENT", "text-embedding-3-small")
API_VERSION = os.getenv("AZURE_OPENAI_API_VERSION", "2024-12-01-preview")

embedding_model = AzureOpenAIEmbeddings(
    azure_deployment=EMBEDDING_DEPLOYMENT,
    api_version=API_VERSION,
    azure_endpoint=os.getenv("AZURE_ENDPOINT"),
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    tiktoken_enabled=False,
    check_embedding_ctx_length=False
)

vector_store = Chroma.from_texts(
    texts=chunks,
    collection_name=COLLECTION_NAME,
    embedding=embedding_model,
    persist_directory=CHROMA_DIR
)

collection = vector_store._collection

results = collection.get(include=["embeddings", "documents", "metadatas"])

print("Number of stored vectors:", len(results["embeddings"]))

# Print first vector
print("First document:", results["documents"][0])
print("First embedding vector length:", len(results["embeddings"][0]))
print("First embedding vector sample:", results["embeddings"][0][:10])  # first 10 dimensions