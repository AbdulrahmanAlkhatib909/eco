# Eco Score prediction 

A machine learning pipeline to predict driving efficiency scores based on vehicle telemetry data. This project uses **Ridge Regression** with a custom preprocessing pipeline (capping, imputation, and scaling).

---

## 📁 Project Structure
```text
eco_score_prediction/
├── data/               # Dataset (CSV)
├── models/             # Saved .joblib model files
├── src/
│   ├── train.py        # Training & Pipeline logic
│   ├── predict.py      # Inference script
│   └── utils.py        # Shared helper functions
├── sample.json         # Example input for prediction
├── requirements.txt    # Library dependencies
└── README.md
```
Get started 

## **1.installation** 
clone the repository and install the requierd requierments 
```bash
git clone [https://github.com/YourUsername/Eco-Score-prediction.git](https://github.com/YourUsername/Eco-Score-prediction.git)
cd Eco-Score-prediction
pip install -r requirements.txt
```

## **2.Training the model**
To train the Ridge model and save the pipeline to the model dir.
```bash
python -m src.train --model_dir models --test_dit data
```

## **3- evaluate the model**
to test the model using the test set and save the result of test (RMSE,MAE) in json file in reports/figures
```bash
python -m src.evaluate --model_path models/Ridge_pipeline.joblib --test_path data/test_set.joblib --reports_dir reports 
```

## **4- predict**
to load the model, the sample in file with sample.json name and print the prediction 


```bash 
python -m src.predict --model_path models/Ridge_pipeline.joblib --input sample.json
```

## pipeline Details
* Features: 

    in the EDA we found these features have the highest correlation, and we have linear relationship so we select these features -> [harsh braking count , fuel consumption]

* Preprocessing 
    * 1- Median imputation for missing values
   * 2- Outlier Capping: IQR IQR-based fencing to handle extreme telemetry spikes.
   * 3- Standard Scaling for wieght reqularization 

* Algorithm 

    Ridge Regression (Regularized Linear Regression), The relationship between features and target in linear so this is the best and simple choice 

    NOTE: I try some others models in EDA 

## Performance
    Primary Metric: Mean Absolute Error (MAE),Root Mean Squered Erroe (RMSE) 
    Best Alpha: 1.0 (Tuned via GridSearchCV)

## Result
    "rmse": 9.762647225848562,
    "MAE": 7.791437170116045




