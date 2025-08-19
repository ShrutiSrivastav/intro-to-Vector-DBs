import os
from dotenv import load_dotenv
from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import CharacterTextSplitter
from langchain_openai import AzureOpenAIEmbeddings
from langchain_pinecone import PineconeVectorStore

load_dotenv()

if __name__ == "__main__":
    print("Ingesting.....")
    loader = TextLoader("mediumblog1.txt", encoding="utf-8")
    documents = loader.load()

    print("Splitting .....")
    text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=0)
    split_documents = text_splitter.split_documents(documents)
    print(f"created {len(split_documents)} chunks")
    
    print("Creating embeddings.....")
    embeddings = AzureOpenAIEmbeddings(
        azure_deployment="text-embedding-ada-002",
        api_key=os.environ.get("OPENAI_API_KEY"),
        azure_endpoint="https://ai-learning-shruti.openai.azure.com/",
        api_version="2023-05-15"
    )

    print("Ingesting")
    PineconeVectorStore.from_documents(
        split_documents,
        embeddings,
        index_name=os.getenv("INDEX_NAME"),
    )
    print("Ingestion complete")
