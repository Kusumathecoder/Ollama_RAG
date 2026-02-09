from langchain_community.document_loaders import TextLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import OllamaEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.llms import Ollama

# 1. Load text file
loader = TextLoader("sample.txt", encoding="utf-8")
documents = loader.load()

# 2. Split text
text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)
docs = text_splitter.split_documents(documents)

# 3. Create embeddings
embeddings = OllamaEmbeddings(model="llama3.1")

# 4. Store in vector DB
vectorstore = FAISS.from_documents(docs, embeddings)

# 5. Create retriever
retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

# 6. LLM
llm = Ollama(model="llama3.1")

# 7. Manual RAG (new recommended approach)
query = "What is cloud?"

retrieved_docs = retriever.invoke(query)
context = "\n\n".join([doc.page_content for doc in retrieved_docs])

prompt = f"""
Use the context below to answer the question.

Context:
{context}

Question:
{query}
"""

response = llm.invoke(prompt)

print("\nAnswer:\n", response)
