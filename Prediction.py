# -*- coding: utf-8 -*-

import pandas as pd
import joblib
from sklearn.metrics import classification_report
import os

modelsScalerPath = os.path.join (os.path.dirname(__file__), '..\Models&Scaler/') #Path to models and scaler
modelPath = os.path.join (os.path.dirname(__file__), '..\Model/') #Path to models
datasetEncryptedPath = os.path.join (os.path.dirname(__file__), '..\Data_encrypted\Dataset/') #Path to dataset Encrypted

def import_scaler(path, filename):
    #import scaler    
    return joblib.load(os.path.join(path,filename))
    
def import_CSV_to_DF(path, filename):
    df = pd.read_csv(os.path.join(path, filename), header=0, index_col = 0)
    return df

def import_model(path, filename):
    return joblib.load(os.path.join(path,filename)) 

def apply_scaler(x, scaler):
    return scaler.transform(x)

def get_X_Y_fromDF(df_grouped):
    x, y = df_grouped.drop('Resigned', axis=1), df_grouped['Resigned']
    return x, y

def prediction_X(model, x):
    return model.predict(x)

def Confusion_Matrix(y, y_predicted):
    return pd.crosstab(y, y_predicted, rownames=['Real class'], colnames=['Predicted class'])

def Classification_report(y, y_predicted):
    return classification_report(y, y_predicted)


def run():
    vclf = import_model (modelsScalerPath, "VotingClassifier.cls")
    scaler = import_scaler(modelsScalerPath, "Scaler.bin")
    df_grouped = import_CSV_to_DF(datasetEncryptedPath,"df_grouped.csv"  )
    
    features, target = df_grouped.drop('Resigned', axis=1), df_grouped['Resigned']
    features_scaled = apply_scaler(features, scaler)
    
    #Prediction
    y_pred = vclf.predict(features_scaled)

    print(pd.crosstab(target, y_pred, rownames=['Real class'], colnames=['Predicted class']))
    print("\nClassification Report:\n",classification_report(target, y_pred))

if __name__ == "__main__":
    run()

