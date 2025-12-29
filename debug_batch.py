import pandas as pd
import os
import pickle
from src.preprocess import preprocess_text

# Load Data
try:
    df = pd.read_csv("data/test_batch.csv")
    print("DataFrame Head:")
    print(df.head())
    print("\nColumns:", df.columns)
    print("\nShape:", df.shape)
except Exception as e:
    print(f"Error reading CSV: {e}")
    exit()

# Load Model
MODEL_PATH = os.path.join("models", "sentiment_model.pkl")
try:
    with open(MODEL_PATH, 'rb') as f:
        model = pickle.load(f)
    print("\nModel loaded successfully.")
    print("Classes:", model.classes_)
except Exception as e:
    print(f"Error loading model: {e}")
    exit()

# Processing
print("\n--- Processing ---")
try:
    # Mimic app.py logic
    df['processed_text'] = df['text'].astype(str).apply(preprocess_text)
    
    print("\nSample Processed Text:")
    print(df[['text', 'processed_text']].head())
    
    # Predict
    predictions = model.predict(df['processed_text'])
    df['prediction'] = predictions
    
    print("\nPrediction Distribution:")
    print(df['prediction'].value_counts())
    
    print("\nSample Predictions:")
    print(df[['text', 'prediction']].head(10))

except Exception as e:
    print(f"Error during processing/prediction: {e}")
