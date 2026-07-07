import sys
import os
import json
import argparse
import logging
import pandas as pd
import joblib
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, classification_report

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

from preprocess import preprocess_text

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def train_model(input_path: str, output_dir: str):
    logger.info(f"Loading from {input_path}")
    df = pd.read_csv(input_path)

    logger.info("Preprocessing")
    df['clean_text'] = df['review'].apply(preprocess_text)
    df['target'] = df['sentiment'].map({'positive': 1, 'negative': 0})

    X_train, X_val, y_train, y_val = train_test_split(
        df['clean_text'], df['target'], test_size=0.2, random_state=42, stratify=df['target']
    )

    pipeline = Pipeline([
        ('vect', CountVectorizer(ngram_range=(1, 2))),
        ('clf', LogisticRegression(max_iter=1000, random_state=42))
    ])
    logger.info("Training")
    pipeline.fit(X_train, y_train)

    val_acc = accuracy_score(y_val, pipeline.predict(X_val))
    logger.info(f"Validation Accuracy: {val_acc:.4f}")

    os.makedirs(output_dir, exist_ok=True)

    model_path = os.path.join(output_dir, "model.pkl")
    joblib.dump(pipeline, model_path)

    metrics_path = os.path.join(output_dir, "metrics.json")
    with open(metrics_path, "w") as f:
        json.dump({"validation_accuracy": val_acc}, f)
        
    logger.info(f"Artifacts saved to {output_dir}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", type=str, default="data/raw/train.csv")
    parser.add_argument("--output-dir", type=str, default="outputs")
    args = parser.parse_args()
    
    train_model(args.input, args.output_dir)