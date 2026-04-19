from __future__ import annotations

import argparse
from pathlib import Path
import joblib
import numpy as np
import pandas as pd

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import Ridge
from sklearn.preprocessing import FunctionTransformer
from sklearn import set_config
from src.utils import ensure_dir
from src.utils import apply_capping
from sklearn.model_selection import train_test_split

ROOT_DIR = Path(__file__).resolve().parent.parent

def get_data()-> tuple(pd.DataFrame,pd.Series):
    data_path = ROOT_DIR / "data" / "eco_driving_score.csv"
    data = pd.read_csv(data_path)
    X = data.drop('eco_score',axis=1)
    y = data['eco_score']
    return X,y

def get_fences(df,columns):
    fences ={}
    for col in columns:
        Q1 = df[col].quantile(0.25)
        Q3 = df[col].quantile(0.75)
        IQR = Q3 - Q1
        fences[col] = (Q1-1.5*IQR,Q3+1.5*IQR)
    return fences

 

def build_processor(feature_names:list[str],final_fences) -> ColumnTransformer:
    num_pipeline = Pipeline([
        ('imputer',SimpleImputer(strategy='median')),
        ("capping",FunctionTransformer(apply_capping,kw_args={'fences' :final_fences})),
        ('scaler',StandardScaler())
    ])
    processeor = ColumnTransformer([
        ('numeric',num_pipeline,feature_names)
    ],
    remainder='drop'
    )

    return processeor



def main(model_dir:str,test_dir:str)->None:
    X,y = get_data()
    X_train,X_test,y_train,y_test = train_test_split(X,y,test_size=0.2,random_state=42)

    set_config(transform_output='pandas')

    cols = ['harsh_braking_count', 'fuel_consumption']
    final_fence = get_fences(X_train,cols)

    preprocessor = build_processor(cols,final_fence)
    
    pipeline = Pipeline([
        ('preprocessing', preprocessor),
        ('model',Ridge(alpha=1))
    ])

    pipeline.fit(X_train,y_train)

    mod_path = ROOT_DIR/model_dir
    ensure_dir(mod_path)
    model_path = mod_path/ "Ridge_pipeline.joblib"
    joblib.dump(pipeline,model_path)

    tes_path = ROOT_DIR/test_dir
    ensure_dir(tes_path)
    test_path= tes_path /"test_set.joblib"
    joblib.dump({"X_test":X_test,"y_test":y_test},test_path)
    
    print(f"Saved model to: {model_path}")
    print(f"saved test data to:{test_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model_dir",type=str,default='models')
    parser.add_argument("--test_dir",type=str, default="data")
    args = parser.parse_args()

    main(args.model_dir,args.test_dir)


