from dotenv import load_dotenv
from langchain_core.prompts import ChatPromptTemplate
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAIEmbeddings
from langchain_core.messages import HumanMessage
from langchain_pinecone import PineconeVectorStore
import os
from typing import List
from langchain_core.documents import Document

load_dotenv()

print("Initializing..")

# LLM init
llm = ChatGoogleGenerativeAI(model="gemini-2.5-flash", google_api_key=os.environ.get("GOOGLE_API_KEY"))

# Embeddings init
embeddings = GoogleGenerativeAIEmbeddings(
    model="gemini-embedding-2-preview",
    google_api_key=os.environ.get("GOOGLE_API_KEY"),
    output_dimensionality=1536,  # must match Pinecone index dimension
)

# Vector store init
vectorstore = PineconeVectorStore(index_name=os.environ.get("INDEX_NAME"), embedding=embeddings)

# Retriever init
retriever = vectorstore.as_retriever(kwargs={"k": 3})

prompt_template = ChatPromptTemplate.from_template(
    """
    Answer the question based onlyu on the following context:
    {context}
    Question: {question}
    Provide a detailed answer:
    """
)

def format_docs(docs: List[Document]):
    """Format retrieved documents into a string"""
    return "\n\n".join(doc.page_content for doc in docs)

def retrival_chain_without_lcel(query: str) -> str:
    """Manually retrieve documents, format them and generate the response"""

    # step 1: retrieve relevant documents from vector store
    docs = retriever.invoke(query)

    # step 2: format documents
    formatted_docs = format_docs(docs)

    # step 3: generate response, pass in the formatted documents and the query as prompt template
    response = llm.invoke(prompt_template.format_messages(context=formatted_docs, question=query))
    return response.content

def retrival_chain_with_lcel(query: str) -> str:
    """Use LangChain's LCEL to retrieve documents, format them and generate the response"""
    pass

if __name__ == "__main__":
    print("Retrieving...")
    query = "What is the use of martingales?"
    response = retrival_chain_without_lcel(query)
    print(response)

