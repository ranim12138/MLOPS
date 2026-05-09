FROM python:3.11-slim

WORKDIR /app

# Install dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application
COPY app.py .

# Copy encoding maps
COPY reg_encoding_maps.json ./reg_encoding_maps.json

# Copy all model directories and root-level pkl files
COPY models/ ./models/
COPY models_marketing/ ./models_marketing/

# Root-level pkl files (Finance + Produit)
COPY kmeans_model.pkl ./kmeans_model.pkl
COPY scaler.pkl ./scaler.pkl
COPY model_hgb.pkl ./model_hgb.pkl
COPY model_xgb.pkl ./model_xgb.pkl
COPY model_cl5.pkl ./model_cl5.pkl
COPY reg_scaler.pkl ./reg_scaler.pkl

# ARIMA forecast
COPY arima_forecast.json ./arima_forecast.json

# Create logs directory
RUN mkdir -p /app/logs

EXPOSE 5000

CMD ["python", "-u", "app.py"]
