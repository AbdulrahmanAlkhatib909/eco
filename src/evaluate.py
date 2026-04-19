from __future__ import annotations
import joblib
from sklearn.metrics import mean_absolute_error,mean_squared_error
import argparse 
import numpy as np 
from pathlib import Path
from src.utils import ensure_dir,save_json
from sklearn import set_config

def rmse(pred,real):
    return np.sqrt(mean_squared_error(real,pred))

def main(model_path:str,test_path:str,report_dir:str)-> None:
    set_config(transform_output="pandas")
    split = joblib.load(test_path)
    pipeline = joblib.load(model_path)
    X_test = split['X_test']
    y_test = split['y_test']

    preds = pipeline.predict(X_test)

    mae = mean_absolute_error(y_test,preds)
    rmse_value = rmse(preds,y_test)

    metrics = {
        "Model_path" : model_path,
        "rmse": rmse_value,
        "MAE":mae
    }

    report = Path(report_dir)
    ensure_dir(report/"figures")

    save_json(report / "metrics.json",metrics)
    


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_path",type=str,default="models/Ridge_pipeline.joblib")
    parser.add_argument("--test_path",type=str,default="data/test_set.joblib")
    parser.add_argument("--report_dir",type=str,default="reports")
    args = parser.parse_args()

    main(args.model_path,args.test_path,args.report_dir)

