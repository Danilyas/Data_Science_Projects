import sys
import os
import argparse
import logging
import pandas as pd
import joblib
import json
from sklearn.metrics import accuracy_score

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)

from preprocess import preprocess_text

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def run_inference(model_path: str, input_path: str, output_dir: str):
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found at {model_path}")
    
    logger.info(f"Model from {model_path}")
    pipeline = joblib.load(model_path)

    logger.info(f"Input data from {input_path}")
    df = pd.read_csv(input_path)
    
    if 'review' not in df.columns:
        raise ValueError("Input CSV must contain a 'review' column.")

    logger.info("Preprocessing")
    df['clean_text'] = df['review'].apply(preprocess_text)

    logger.info("Inference")
    predictions = pipeline.predict(df['clean_text'])
    
    df['prediction'] = predictions
    df['prediction_label'] = df['prediction'].map({1: 'positive', 0: 'negative'})

    os.makedirs(output_dir, exist_ok=True)
    pred_path = os.path.join(output_dir, "predictions.csv")
    df[['review', 'prediction_label']].to_csv(pred_path, index=False)
    logger.info(f"Saved predictions to {pred_path}")

    if 'sentiment' in df.columns:
        logger.info("Metrics calculation")
        df['target'] = df['sentiment'].map({'positive': 1, 'negative': 0})
        acc = accuracy_score(df['target'], predictions)
        logger.info(f"Test Accuracy: {acc:.4f}")

        with open(os.path.join(output_dir, "inference_metrics.json"), "w") as f:
            json.dump({"test_accuracy": acc}, f)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=str, default="outputs/model.pkl")
    parser.add_argument("--input", type=str, default="data/raw/inference.csv")
    parser.add_argument("--output-dir", type=str, default="outputs")
    args = parser.parse_args()
    
    run_inference(args.model_path, args.input, args.output_dir)