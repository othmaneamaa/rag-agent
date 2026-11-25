FROM python:3.11-slim

WORKDIR /app

# Dependances systeme minimales (chromadb peut avoir besoin de build-essential sur certaines images)
RUN pip install --no-cache-dir --upgrade pip

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY . .

# Le vector store et le modèle ne sont pas dans l'image : ils se créent à l'exécution
ENV OLLAMA_BASE_URL=http://host.docker.internal:11434
ENV LLM_MODEL=llama3.2

EXPOSE 8000

CMD ["python", "-m", "uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000"]
