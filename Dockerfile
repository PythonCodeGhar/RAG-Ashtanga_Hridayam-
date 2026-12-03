
FROM python:3.14-slim

WORKDIR /app

COPY requirements.txt .

RUN pip install --no-cache-dir -r requirements.txt

COPY . .

CMD ["sh", "-c", "uvicorn Astang_rag2_fastapi:api1 --host 0.0.0.0 --port ${PORT:-8000}"]


EXPOSE 8000

CMD ["sh", "-c", "uvicorn Astang_rag2_fastapi:api1 --host 0.0.0.0 --port ${PORT:-8000}"]



