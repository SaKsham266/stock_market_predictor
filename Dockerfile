FROM python:3.11-slim

WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .

EXPOSE 8000 8501
# API by default; docker-compose.yml also runs the Streamlit front end from this image
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
