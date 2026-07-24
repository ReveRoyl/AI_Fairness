#!/usr/bin/env python
# coding: utf-8

# In[ ]:


# Title: Functions to perform pre-processing steps and tune model hyperparameters using cross-validation
# Author: Ciel Burges
# Started: 26/06/2026

# Import libraries
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.feature_selection import VarianceThreshold
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import (StratifiedKFold, GridSearchCV)

def prepare_model(X_train, X_test):

    """
    FUNCTION FOR PRE-PROCESSING STEPS:
    1. Remove predictors with variance == 0
    2. Scale continuous predictors using StandardScaler
    3. Return pre-processed train and test sets
    """  

    # VarianceThreshold: Remove features with zero variance 
    selector = VarianceThreshold()
    vt_train = selector.fit_transform(X_train)
    vt_test = selector.transform(X_test)
    
    # Save column names (in case some were dropped) for converting array to dataframe again
    col_names = selector.get_feature_names_out()
    vt_train_df = pd.DataFrame(vt_train, columns=col_names, index=X_train.index)
    vt_test_df = pd.DataFrame(vt_test, columns=col_names, index=X_test.index)
    
    # Make dataframe binary variable columns to NOT use for scaling
    binary_var = ['ChestPain_Asymptomatic', 'ChestPain_Atypical angina','ChestPain_Non-anginal pain', 
                  'ChestPain_Typical angina', 'ExerciseInducedAngina', 'Sex_Male','HighBloodSugar'] 
    
    # Extract names of columns of binary variables if not dropped by VarianceThreshold 
    binary_cols = []
    for i in col_names:
        if i in binary_var:
            binary_cols.append(i)
    # Create dataframe of binary variables only:        
    binary_train_df = vt_train_df[binary_cols].astype(int)
    binary_test_df = vt_test_df[binary_cols].astype(int)
    
    # List of numerical variables to be scaled
    scale_cols = [col for col in col_names if col not in binary_cols]
            
    # StandardScaler: Scale continuous features
    scaler = StandardScaler()
    trans_train = scaler.fit_transform(vt_train_df[scale_cols])
    trans_test = scaler.transform(vt_test_df[scale_cols])
    
    # Transform arrays of scaled columns back to DataFrames
    train_tf = pd.DataFrame(trans_train, columns=scale_cols, index=X_train.index)
    test_tf = pd.DataFrame(trans_test, columns=scale_cols, index=X_test.index)
    
    # Merge binary variables and scaled variables back together
    X_train_tf = pd.concat([binary_train_df, train_tf], axis = 1)
    X_test_tf = pd.concat([binary_test_df, test_tf], axis = 1)
    return X_train_tf, X_test_tf



def tune_elastic_net(X_train, y_train, sample_weight, random_state, i):

    """
    Function to perform hyperparameter tuning using 5-fold cross-validation for elastic-net model
    """
    
    # Initiate elastic net model with balanced class weights
    model = LogisticRegression(penalty='elasticnet', solver='saga', max_iter=100000, class_weight='balanced', random_state=random_state, n_jobs=1)
    
    # Define stratified split function (5 splits)
    kfold = StratifiedKFold(n_splits=5, shuffle=True, random_state=random_state)

    # Define parameters for grid search:
    # where lambda search grid: 100 values from 0.001 to 4 for parameter C, a log spaced distribution of lambda 
    # (between 4.0 and almost 0) (i.e., 2^seq(from = 2, to = -10, length = 100))
    # and where l1_ratio=1 is Lasso and l1_ratio=0 is Ridge regularisation
    param_grid = {'C' : [0.001061264514185603, 0.001153313145927276, 0.001253345603088773, 0.0013620543616703182, 0.0014801919594828103, 
                         0.0016085762056007294, 0.001748095841656196, 0.0018997166941646213, 0.0020644883604714463, 0.002243551474603583, 
                         0.002438145603323461, 0.002649617827046233, 0.0028794320650216833, 0.0031291792093344605, 0.0034005881378754866, 
                         0.003695537682521859, 0.00401606963537526, 0.0043644028830946095, 0.004742948767168152, 0.00515432777645662, 
                         0.005601387687561824, 0.006087223278597654, 0.0066151977528322425, 0.0071889660205068364, 0.0078125, 0.00849011611348483, 
                         0.009226505167418207, 0.010026764824710191, 0.010896434893362545, 0.011841535675862483, 0.012868609644805828, 
                         0.013984766733249568, 0.015197733553316961, 0.01651590688377157, 0.017948411796828673, 0.01950516482658769, 
                         0.02119694261636988, 0.02303545652017345, 0.025033433674675684, 0.027204705103003875, 0.02956430146017487, 
                         0.03212855708300208, 0.034915223064756876, 0.03794359013734522, 0.04123462221165296, 0.04481110150049459, 
                         0.04869778622878123, 0.05292158202265794, 0.05751172816405469, 0.0625, 0.06792092890787864, 0.07381204133934566, 
                         0.0802141185976815, 0.08717147914690034, 0.09473228540689989, 0.10294887715844665, 0.11187813386599654, 0.12158186842653569, 
                         0.13212725507017256, 0.1435872943746294, 0.15604131861270149, 0.16957554093095897, 0.18428365216138765, 0.20026746939740553, 
                         0.217637640824031, 0.23651441168139897, 0.25702845666401664, 0.27932178451805495, 0.30354872109876174, 0.32987697769322355, 
                         0.3584888120039568, 0.3895822898302499, 0.4233726561812636, 0.46009382531243753, 0.5, 0.543367431263029, 0.5904963307147651, 
                         0.6417129487814521, 0.6973718331752027, 0.757858283255199, 0.8235910172675731, 0.8950250709279725, 0.9726549474122855, 
                         1.0570180405613803, 1.148698354997035, 1.2483305489016119, 1.3566043274476718, 1.4742692172911012, 1.6021397551792442, 
                         1.7411011265922482, 1.8921152934511918, 2.056227653312133, 2.2345742761444396, 2.428389768790094, 2.6390158215457884, 
                         2.8679104960316546, 3.116658318641999, 3.3869812494501086, 3.6807506024995003, 4.0], 
                  'l1_ratio' : [0.0, 0.2, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0] }

    # Define search grid (AUC evaluated)
    grid_search = GridSearchCV(model, param_grid, scoring='roc_auc', n_jobs=9, cv=kfold, verbose=0)
    
    # Fit search grid: Run hyperparameter tuning
    grid_result = grid_search.fit(X_train, y_train)
    
    # Print best score (AUC) and best hyperparameters
    print("Best: %f using %s" % (grid_result.best_score_, grid_result.best_params_))
    
    # Fitting best model of iteration to the training data, allows for inclusion of instance weights 'sample_weight' (as created by reweighing)
    elnet_opt = LogisticRegression(penalty='elasticnet', solver='saga', **grid_result.best_params_, random_state=random_state, max_iter=100000, class_weight='balanced')
    elnet_opt = elnet_opt.fit(X_train, y_train, sample_weight=sample_weight)
    return elnet_opt


# In[ ]:




