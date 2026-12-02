from fastapi import FastAPI
from Astang_rag2_1 import rag

api = FastAPI()

@api.get("/rag")

def bot(query:str):
    return rag(query)