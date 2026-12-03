import os
from langchain_community.vectorstores import FAISS
from langchain_cohere import CohereRerank , CohereEmbeddings
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_groq import ChatGroq
from langchain_community.retrievers import BM25Retriever 
from langchain_classic.retrievers import EnsembleRetriever
import joblib
from langsmith import Client
from dotenv import load_dotenv
load_dotenv()

client = Client()

#embed_model = CohereEmbeddings(model="embed-multilingual-v3.0")


embed_model = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
vector_db = FAISS.load_local("faiss_Astang", embeddings=embed_model, allow_dangerous_deserialization=True)
bm25 = joblib.load("bm25_Astang.pkl")

llm = ChatGroq(model="openai/gpt-oss-120b")

retriever = vector_db.as_retriever(search_type='mmr', search_kwargs={'k': 10, 'fetch_k': 20})   
BM25_retriever = bm25
BM25_retriever.k = 10
prompt = ChatPromptTemplate.from_template(
        """You are an expert assistant for Ayurveda texts.
    Answer ONLY from the context below. If the answer is not in the context, say "I could not find this in the book."

    Context:
    {context}

    Question: {query}

    Answer:
    Instruction:
    1. If the answer is not in the context, say "I could not find this in the book.
    2. If the answer is in the context, provide a concise and accurate and helpful answer so user understands easily ."""
    )

Ensemble_retriever = EnsembleRetriever(retrievers=[BM25_retriever, retriever], weights=[0.5, 0.5])
def rag(query:str):
    rerank = CohereRerank(model="rerank-v5.0-fast", top_n=10)
    # if query.lower() == "exit":
    #     break
    chunks = Ensemble_retriever.invoke(query)
    top_10 = rerank.compress_documents(documents=chunks, query=query)
    context = "\n\n".join(chunk.page_content for chunk in top_10)

    chain = prompt | llm 
    resp = chain.invoke({"query": query, "context": context})
    #print(resp.content)
    return {'answer':resp.content}
