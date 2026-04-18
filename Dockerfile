FROM python:3.11-slim

WORKDIR /app

COPY requirements.txt .

# Install dependencies including some build tools needed for C++ extensions if necessary
RUN apt-get update && apt-get install -y build-essential curl && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir -r requirements.txt

# Copy all files
COPY . .

# Expose ports for FastAPI (8000) and Streamlit (8501)
EXPOSE 8000
EXPOSE 8501

# Script to run both FastAPI and Streamlit
RUN echo "#!/bin/bash\n\
uvicorn api:app --host 0.0.0.0 --port 8000 &\n\
streamlit run app.py --server.port 8501 --server.address 0.0.0.0\n\
wait -n\n\
exit $?" > start.sh

RUN chmod +x start.sh

CMD ["./start.sh"]
