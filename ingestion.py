import os
from dotenv import load_dotenv
# document loaders
from langchain_unstructured import UnstructuredLoader
# text splitters
from langchain_text_splitters import CharacterTextSplitter
# embeddings
from langchain_google_genai import GoogleGenerativeAIEmbeddings
# vector stores
from langchain_pinecone import PineconeVectorStore


load_dotenv()

if __name__ == "__main__":
    print("Loading document...")
    loader = UnstructuredLoader(file_path="/Users/akshat.asthana/Desktop/Projects/langchain_dev/martingales.txt")
    document = loader.load()

    print('Splitting...')
    text_splitter = CharacterTextSplitter(chunk_size=1000, chunk_overlap=0)
    chunks = text_splitter.split_documents(document)
    print(f"Split into {len(chunks)} chunks")

    print('Embedding/Vectorizing...')
    embeddings = GoogleGenerativeAIEmbeddings(
        model="gemini-embedding-2-preview",
        google_api_key=os.environ.get("GOOGLE_API_KEY"),
        output_dimensionality=1536,  # must match Pinecone index dimension
    )

    print("Ingesting...")
    PineconeVectorStore.from_documents(chunks, embeddings, index_name=os.environ.get("INDEX_NAME"))
    print("finished ingestion")