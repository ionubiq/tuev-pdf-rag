FROM python:3.11-slim

# Camelot (lattice mode) requires ghostscript for PDF rendering
# OpenCV (camelot dependency) requires these two system libs
RUN apt-get update && apt-get install -y \
    ghostscript \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

COPY src/ ./src/

EXPOSE 8000

CMD ["chainlit", "run", "src/app.py", "--host", "0.0.0.0", "--port", "8000"]