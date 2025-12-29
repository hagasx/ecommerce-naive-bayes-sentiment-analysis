import os
import pandas as pd
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from src.preprocess import preprocess_text

# Paths
DATA_PATH = os.path.join("data", "reviews.csv")
MODEL_PATH = os.path.join("models", "sentiment_model.pkl")
METRICS_PATH = os.path.join("models", "metrics.pkl")

def load_data(path=DATA_PATH):
    """Loads dataset from CSV."""
    if not os.path.exists(path):
        raise FileNotFoundError(f"Dataset not found at {path}")
    return pd.read_csv(path)

def train_model():
    """Trains the Naive Bayes model and saves it."""
    print("Loading data...")
    df = load_data()
    
    print("Preprocessing data...")
    df['processed_text'] = df['text'].apply(preprocess_text)
    
    X = df['processed_text']
    y = df['label']
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Create Pipeline
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer()),
        ('clf', MultinomialNB())
    ])

    # Grid Search Parameters
    parameters = {
        'tfidf__ngram_range': [(1, 1), (1, 2)],  # Unigrams or Bigrams
        'clf__alpha': (0.1, 0.5, 1.0, 0.01)      # Smoothing parameter
    }
    
    print("Performing Grid Search (Automatic Tuning)...")
    grid_search = GridSearchCV(pipeline, parameters, cv=5, n_jobs=-1, verbose=1)
    grid_search.fit(X_train, y_train)
    
    print(f"Best Parameters: {grid_search.best_params_}")
    pipeline = grid_search.best_estimator_

    # Evaluate
    y_pred = pipeline.predict(X_test)
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, output_dict=True)
    conf_matrix = confusion_matrix(y_test, y_pred)
    
    print(f"Model Accuracy: {accuracy:.4f}")
    print("\nClassification Report:\n", classification_report(y_test, y_pred))
    
    # Save model
    print(f"Saving model to {MODEL_PATH}...")
    with open(MODEL_PATH, 'wb') as f:
        pickle.dump(pipeline, f)
        
    # Save metrics
    print(f"Saving metrics to {METRICS_PATH}...")
    metrics = {
        "accuracy": accuracy,
        "classification_report": report,
        "confusion_matrix": conf_matrix,
        "classes": pipeline.classes_
    }
    with open(METRICS_PATH, 'wb') as f:
        pickle.dump(metrics, f)
    
    return pipeline, accuracy, conf_matrix

if __name__ == "__main__":
    train_model()
