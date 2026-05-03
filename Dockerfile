FROM python:3.11-slim

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir \
    flask==3.1.0 \
    flask-cors \
    joblib==1.4.2 \
    numpy \
    scikit-learn==1.7.0 \
    xgboost==2.1.4 \
    pandas \
    prometheus-client==0.19.0

# Copy application
COPY app.py .

# Copy models if present
COPY models/ ./models/

# Copy encoding maps if present
COPY reg_encoding_maps.json ./reg_encoding_maps.json

# Create logs directory
RUN mkdir -p /app/logs

EXPOSE 5000

CMD ["python", "-u", "app.py"]
