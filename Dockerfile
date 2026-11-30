FROM python:3.12-slim

WORKDIR /app

# Install dependencies first so code edits don't re-run pip on rebuild
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY app/ ./app/
COPY model.joblib .

EXPOSE 8501

CMD ["streamlit", "run", "app/app.py", "--server.port=8501", "--server.address=0.0.0.0"]
