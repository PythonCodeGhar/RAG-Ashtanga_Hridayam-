from fastapi import FastAPI

api1 = FastAPI()

@api1.get("/")
def health():
    return {"status": "ok"}

@api1.get("/rag")
def bot(query: str):
    from Astang_rag2_1 import rag   # heavy import happens on the first request
    return rag(query)
