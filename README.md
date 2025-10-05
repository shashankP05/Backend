# 🌾 AgriHub Multi-Model API Server

A Flask API server for agricultural classification using multiple ML models:
- Tomato Classification (4 classes: Damaged, Old, Ripe, Unripe)
- Chilli Pepper Detection 
- Coconut Classification
- Fruit Classification

## 🚀 Deployment on Render

1. Push this repository to GitHub
2. Connect to Render
3. Deploy as Web Service
4. Environment: Python 3
5. Build Command: `pip install -r requirements.txt`
6. Start Command: `gunicorn --bind 0.0.0.0:$PORT api_server:app`

## 📡 API Endpoints

- `GET /health` - Health check
- `POST /predict/tomato` - Tomato classification
- `POST /predict/chilli` - Chilli pepper detection
- `POST /predict/coconut` - Coconut classification  
- `POST /predict/fruit` - Fruit classification

## 📱 Flutter Integration

Use the Render URL (e.g., `https://your-app.onrender.com`) as your base URL in Flutter app.

Example request:
```dart
final response = await http.post(
  Uri.parse('https://your-app.onrender.com/predict/tomato'),
  body: formData,
);
```