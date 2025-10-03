# -*- coding: utf-8 -*-

# Import libraries
import pandas as pd
import numpy as np
import string
#%matplotlib inline
#import matplotlib.pyplot as plt
#import seaborn as sns

from sklearn.model_selection import GridSearchCV, train_test_split, cross_val_score, StratifiedKFold
from sklearn.preprocessing import MinMaxScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.ensemble import VotingClassifier, StackingClassifier
from sklearn.model_selection import cross_validate
from sklearn.metrics import f1_score
from sklearn.metrics import classification_report, make_scorer,recall_score, f1_score
from imblearn.over_sampling import RandomOverSampler
from sklearn.utils import resample
import joblib
import os


datasetEncryptedPath = os.path.join (os.path.dirname(__file__), '..\Data_encrypted\Dataset/') #Path to dataset Encrypted
modelPath = os.path.join (os.path.dirname(__file__), '..\Model/') #Path to models
modelsScalerPath = os.path.join (os.path.dirname(__file__), '..\Models&Scaler/') #Path to models and scaler


def import_CSV_to_DF(path, filename):
    df = pd.read_csv(os.path.join(path, filename), header=0, index_col = 0)
    return df

def resampling_dataset(df_grouped):
    return resample(df_grouped, replace=True, n_samples=2000, random_state = 10)

def oversampling(x,y):
    #Oversampling
    #The dataset is unbalance, so i do Oversampling to increases the number of the class with fewer rows  
    ros = RandomOverSampler()
    X_ro, y_ro = ros.fit_resample(x, y)
    return X_ro, y_ro

def get_X_Y_fromDF(df_grouped, yName):
    #Separating explanatory variables and the target variable
    x, y = df_grouped.drop(yName, axis=1), df_grouped[yName]
    return x, y

def split_train_test(x,y):
    X_train, X_test, y_train, y_test = train_test_split(x, y, stratify= y, test_size=0.25, random_state = 10)
    return X_train, X_test, y_train, y_test
    
    
def clf_Logistic_Regression(x, y):
    #Set parameter for grid search
    params_lr = {'solver': ['liblinear', 'lbfgs'], 'C': [10**(i) for i in range(-4, 3)]}

    #Inizialize model
    clf_lr = LogisticRegression(max_iter=1000)
    
    #GridSearch
    grid_lr = GridSearchCV(clf_lr, param_grid=params_lr, scoring='accuracy', cv=3)    
    
    grid_lr.fit(x, y)
    
    #Setting with best params
    clf_lr = LogisticRegression(**grid_lr.best_params_)
    #Fit model
    clf_lr.fit(x, y)
    
    return clf_lr


def clf_SVC(x, y):
    # SVC
    parameters = {'kernel' : ['linear'], 'gamma' : ['scale',0.1, 1, 10, 50]}
    clf_svc = SVC(kernel = 'linear', gamma = 0.1, probability=True)
    grid_svc = GridSearchCV(estimator = clf_svc,  param_grid=parameters)
    grid_svc.fit(x, y)
    
    # Train the modelwith best params
    clf_svc = SVC(**grid_svc.best_params_, probability=True)
    clf_svc.fit(x, y)
    
    return clf_svc


def clf_randomForest(x, y):
    parameters = {'max_features': ['sqrt', 'log2', None],'min_samples_split' : range(2, 31)}

    clf_rf = RandomForestClassifier(max_features = 'sqrt', min_samples_split = 2)
    grid_rf = GridSearchCV(estimator = clf_rf,  param_grid=parameters)
    grid_rf.fit(x, y)
    
    # Train the model whit best params
    clf_rf = RandomForestClassifier(**grid_rf.best_params_)
    clf_rf.fit(x, y)
    
    return clf_rf
    
def clf_Voting_Classifier(x, y, clf_lr, clf_rf, clf_svc):
    vclf = VotingClassifier(estimators=[('svc', clf_svc), ('rf', clf_rf), ('lr', clf_lr)], voting='soft')
    vclf.fit(x, y)
    
    return vclf
                
def prediction_X(model, x):
    return model.predict(x)

def Confusion_Matrix(y, y_predicted):
    return pd.crosstab(y, y_predicted, rownames=['Real class'], colnames=['Predicted class'])

def Classification_report(y, y_predicted):
    return classification_report(y, y_predicted)
    
def export_model(model, path, modelName):
    joblib.dump(model, os.path.join(modelsScalerPath, modelName))
    
def export_scaler(scaler, path, scalerName):
    joblib.dump(scaler, os.path.join(modelsScalerPath,scalerName))
    
    
def run():
    df_grouped = import_CSV_to_DF(datasetEncryptedPath,"df_grouped.csv")
    
    #Resampling Dataset
    df_resampled = resampling_dataset(df_grouped)
    
    #Separating explanatory variables and the target variable
    features_res, target_res = get_X_Y_fromDF(df_resampled, 'Resigned')
    
    #Create training and test set
    X_train, X_test, y_train, y_test = split_train_test(features_res, target_res)
    
    #Scaling features of train and test set
    scaler = MinMaxScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    
    #Overampling for unbalanced Dataset to increases the number of the class with fewer rows  
    X_ro, y_ro = oversampling(X_train, y_train)
    
    clf_lr = clf_Logistic_Regression(X_ro, y_ro)
    clf_svc = clf_SVC(X_ro, y_ro)
    clf_rf = clf_randomForest(X_ro, y_ro)
    clf_vc = clf_Voting_Classifier(X_ro, y_ro, clf_lr, clf_svc, clf_rf)
    
    # Apply the model to the test set
    y_train_pred = clf_vc.predict(X_train)
    y_test_pred = clf_vc.predict(X_test)
    
    #Predict on train set
    print("\n----PREDICTION ON TRAIN SET----\n CONFUSION MATRIX \n", Confusion_Matrix(y_train, y_train_pred))
    print("\n----CLASSIFICATIONR REPORT----\n",Classification_report(y_train, y_train_pred))
    

    #Prediction on test set
    print("\n----PREDICTION ON TEST SET----\n CONFUSION MATRIX \n", Confusion_Matrix(y_test, y_test_pred))
    print("\n----CLASSIFICATIONR REPORT----\n",Classification_report(y_test, y_test_pred))
    
    #Export Scaler
    export_scaler(scaler, modelsScalerPath, "Scaler.bin")
    
    #Export Model
    export_model(clf_vc, modelsScalerPath, "VotingClassifier.cls")
    

if __name__ == "__main__":
    run()    