FROM python:3.12-slim
WORKDIR /app
RUN apt-get update && apt-get upgrade -y \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --upgrade pip==26.1
RUN pip install --no-cache-dir fastapi uvicorn python-multipart httpx mysql-connector-python
COPY api.py .
RUN mkdir -p temp_imgs
EXPOSE 8080
CMD ["uvicorn", "api:app", "--host", "0.0.0.0", "--port", "8080"]
