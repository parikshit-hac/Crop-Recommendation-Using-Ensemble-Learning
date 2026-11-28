# Crop Recommendation Using Ensemble Learning

A machine learning-based web application that recommends the most suitable crop from soil nutrients and climate conditions.

## Features

- Recommends from 22 crop categories
- Flask REST API for predictions
- Responsive, browser-based interface
- Pre-trained ML model and feature scaler
- Supports Nitrogen, Phosphorus, Potassium, temperature, humidity, pH, and rainfall inputs

## Supported Crops

Rice, Maize, Jute, Cotton, Coconut, Papaya, Orange, Apple, Muskmelon, Watermelon, Grapes, Mango, Banana, Pomegranate, Lentil, Blackgram, Mungbean, Mothbeans, Pigeonpeas, Kidneybeans, Chickpea, and Coffee.

## Project Structure

```text
Crop-Recommendation-Using-Ensemble-Learning/
├── app.py
├── templates/
│   └── index.html
├── Crop_recommendation.csv
├── Crop Classification With Recommendation System.ipynb
├── model.pkl
├── minmaxscaler.pkl
└── requirements.txt
```

## Dataset

The project uses `Crop_recommendation.csv`, containing 2,200 records with 100 samples for each of the 22 crop classes.

| Feature | Description |
|---|---|
| N | Ratio of Nitrogen in soil |
| P | Ratio of Phosphorus in soil |
| K | Ratio of Potassium in soil |
| temperature | Temperature in degrees Celsius |
| humidity | Relative humidity in percentage |
| ph | Soil pH value |
| rainfall | Rainfall in millimeters |

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/parikshit-hac/Crop-Recommendation-Using-Ensemble-Learning.git
cd Crop-Recommendation-Using-Ensemble-Learning
```

### 2. Create a virtual environment

```bash
python -m venv venv
```

Activate it:

```bash
# Windows
venv\Scripts\activate

# macOS/Linux
source venv/bin/activate
```

### 3. Install dependencies

```bash
pip install -r requirements.txt
```

## Usage

Start the Flask application:

```bash
python app.py
```

Open:

```text
http://localhost:5000
```

Enter the soil and climate values and select **Get Recommendation** to view the predicted crop.

## API

### Health Check

```http
GET /health
```

Example response:

```json
{
  "status": "API is running"
}
```

### Crop Prediction

```http
POST /predict
Content-Type: application/json
```

Example request:

```json
{
  "N": 90,
  "P": 42,
  "K": 43,
  "temperature": 20.8,
  "humidity": 82,
  "ph": 6.5,
  "rainfall": 202.9
}
```

Example response:

```json
{
  "success": true,
  "crop": "Rice",
  "crop_id": 1
}
```

## Technologies Used

- Python
- Flask
- Flask-CORS
- NumPy
- Pandas
- Scikit-learn
- HTML, CSS, and JavaScript
- Jupyter Notebook

## Future Improvements

- Add probability scores for each crop
- Display model confidence
- Improve input validation
- Add charts and model performance metrics
- Deploy using Docker or a cloud platform
- Support retraining with new agricultural data
