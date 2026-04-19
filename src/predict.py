from __future__ import annotations
import joblib
import argparse
import pandas as pd
import json
import ast
import os
from sklearn import set_config
from src.utils import apply_capping

def main(model_path: str, input_data: str) -> None:
    pipeline = joblib.load(model_path)
    set_config(transform_output="pandas")

    if os.path.exists(input_data) and input_data.endswith('.json'):
        with open(input_data, 'r') as f:
            row = json.load(f)
        print(f"Reading input from file: {input_data}")
    else:
        try:
            row = json.loads(input_data)
        except json.JSONDecodeError:
            row = ast.literal_eval(input_data)

    # 3. Convert to DataFrame and Predict
    input_df = pd.DataFrame([row])
    
    # The pipeline automatically applies imputer -> capping -> scaler -> model
    prediction = pipeline.predict(input_df)[0]
    
    print("-" * 30)
    print(f"The Predicted Eco Score = {prediction:.2f}")
    print("-" * 30)

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path", type=str, required=True)
    parser.add_argument("--input", type=str, required=True, help="Path to a .json file or a JSON string")
    arg = parser.parse_args()

    main(arg.model_path, arg.input)