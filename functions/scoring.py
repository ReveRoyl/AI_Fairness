#!/usr/bin/env python
# coding: utf-8

# In[ ]:


# Title: Scoring functions for model performance and fairness evaluations
# Author: Ciel Burges
# Started: 26/06/2026

# Import libraries
import pandas as pd
import numpy as np
from sklearn.metrics import accuracy_score, balanced_accuracy_score, roc_auc_score, recall_score, f1_score, confusion_matrix
from aif360.metrics import BinaryLabelDatasetMetric, ClassificationMetric

# ---------------------------------------------------------------------------------------------------------------
# Functions to calculate basic metrics from confusion matrix 
# ---------------------------------------------------------------------------------------------------------------

# Note: functions in this section were adapted from Ewan Carr, see
# <https://github.com/ewancarr/tda-prediction/blob/main/functions.py>)

# False positives
def fp(y_true, y_proba, threshold=0.5):
    y_pred = y_proba > threshold
    return(confusion_matrix(y_true, y_pred)[0, 1])

# False negatives
def fn(y_true, y_proba, threshold=0.5):
    y_pred = y_proba > threshold
    return(confusion_matrix(y_true, y_pred)[1, 0])

# True positives
def tp(y_true, y_proba, threshold=0.5):
    y_pred = y_proba > threshold
    return(confusion_matrix(y_true, y_pred)[1, 1])

# True negatives
def tn(y_true, y_proba, threshold=0.5):
    y_pred = y_proba > threshold
    return(confusion_matrix(y_true, y_pred)[0, 0])

# Negative predictive value (NPV)
def calc_npv(y_true, y_prob, threshold=0.5):
    y_pred = y_prob > threshold
    n_tn = int(tn(y_true, y_pred))
    n_fn = int(fn(y_true, y_pred))
    if n_tn == 0:
        npv = np.nan
    else:
        with np.errstate(invalid='ignore'):
            npv = np.mean(n_tn / (n_tn + n_fn))
    return(npv)

# Positive predictive value (PPV)
def calc_ppv(y_true, y_prob, threshold=0.5):
    y_pred = y_prob > threshold
    n_tp = int(tp(y_true, y_pred))
    n_fp = int(fp(y_true, y_pred))
    if n_tp == 0:
        ppv = np.nan
    else:
        with np.errstate(invalid='ignore'):
            ppv = np.mean(n_tp / (n_tp + n_fp))
    return(ppv)

# ---------------------------------------------------------------------------------------------------------------
# Functions to compute and store performance and fairness metrics
# ---------------------------------------------------------------------------------------------------------------

# Note: Functions in this section were adapted from Dang et al. (2024), see 
# <https://github.com/ngoc-vien-dang/FairML-Depression/blob/main/FairML/utils/helper.py>

def evaluate_class_mdl(fitted_model, X_train, X_test, y_train, y_test, predopts={},threshold = 0.5):

    """
    Uses best model from inner loop to make predictions on test data in outer loop. 
    """

    # Initialise dictionary
    eval_dict = {}
    y_train_pred = fitted_model.predict(X_train, **predopts).squeeze()
        
    # Get predicted probabilities, predicted label, true label (control for case where categorical (not binary) outcome
    if len(np.unique(y_train_pred)) > 2:
        y_test_prob = fitted_model.predict(X_test, **predopts).squeeze()
        y_test_pred = np.where(y_test_prob > threshold, 1, 0)
    else:   
        y_test_prob = fitted_model.predict_proba(X_test, **predopts)[:,1]
        y_test_pred = np.where(y_test_prob > threshold, 1, 0)
    
    return evaluate_class_metrics_mdl(y_test_prob, y_test_pred, y_test)


def evaluate_class_metrics_mdl(y_test_prob, y_test_pred, y_test):  

    """
    Computes and stores overall performance metrics
    """
    
    # Initialise dictionary
    eval_dict = {}
    
    # Store predicted label and predicted probability of outcome = 1
    eval_dict['probs_test'] = y_test_prob
    eval_dict['preds_test'] = y_test_pred
    
    # Store performance metrics
    eval_dict['roc_auc_test'] = roc_auc_score(y_test, y_test_prob) # AUC
    eval_dict['bacc_test'] = balanced_accuracy_score(y_test, y_test_pred) # Balanced accuracy
    eval_dict['acc_test'] = accuracy_score(y_test, y_test_pred) # Accuracy
    eval_dict['sensitivity'] = recall_score(y_test, y_test_pred) # Sensitivity
    eval_dict['specificity'] = recall_score(y_test, y_test_pred, pos_label=0) # Specificity
    eval_dict['precision'] = calc_ppv(y_test, y_test_prob) # PPV / precision
    eval_dict['f1_score'] = f1_score(y_test, y_test_pred)  # F1 score
    eval_dict['NPV'] = calc_npv(y_test, y_test_prob) # NPV
    
    return eval_dict


def compute_aif_metrics(dataset_true, dataset_pred, unprivileged_groups, privileged_groups):

    """
    Computes selected fairness metrics using AIF360
    """

    metrics_cls = ClassificationMetric(dataset_true, dataset_pred, 
                                       unprivileged_groups=unprivileged_groups,
                                       privileged_groups=privileged_groups)
    metrics_dict = {}
    
    # Disparate impact
    metrics_dict["DI"] = metrics_cls.disparate_impact()
    # Equal opportunity difference
    metrics_dict["EOD"] = metrics_cls.equal_opportunity_difference()
    # Statistical parity difference
    metrics_dict["SPD"] = metrics_cls.statistical_parity_difference()
    # Average odds difference
    metrics_dict["AOD"] = metrics_cls.average_odds_difference()
    # Average absolute odds difference
    metrics_dict["AAOD"] = metrics_cls.average_abs_odds_difference()
    # Average predictive value difference
    metrics_dict["APVD"] = metrics_cls.average_predictive_value_difference()
   
    return metrics_dict, metrics_cls


def compute_boolean_conditioning_vector(X,condition=None):

    """
    Prepares subgroups defined by protected feature for performance metrics by subgroup
    """
    
    feature_names = X.columns.tolist()
    X = X.to_numpy()
    overall_cond = np.zeros(X.shape[0], dtype=bool)
    
    for group in condition:
        group_cond = np.ones(X.shape[0], dtype=bool)
        
        for name, val in group.items():
            index = feature_names.index(name)
            group_cond = np.logical_and(group_cond, X[:, index] == val)
            
        overall_cond = np.logical_or(overall_cond, group_cond)
        
    return overall_cond

    
def performance_measures(X, y_true, y_pred, positive_label, negative_label, condition, group):

    """
    Computes performance metrics per subgroup defined by protected feature
    """
    
    class_rate_dict = {}
    w = np.ones(X.shape[0], dtype=int)
    cond_vec = compute_boolean_conditioning_vector(X,condition)
    # to prevent broadcasts
    y_true = pd.Series.to_numpy(y_true)
    y_pred = y_pred.ravel()

    y_true_pos = (y_true == positive_label)
    y_true_neg = (y_true == negative_label)
    y_pred_pos = np.logical_and(y_pred == positive_label, cond_vec)
    y_pred_neg = np.logical_and(y_pred == negative_label, cond_vec)

    # True/false positives/negatives per subgroup
    TP = np.sum(w[np.logical_and(y_true_pos, y_pred_pos)], dtype=np.float64)
    FP = np.sum(w[np.logical_and(y_true_neg, y_pred_pos)], dtype=np.float64)
    TN = np.sum(w[np.logical_and(y_true_neg, y_pred_neg)], dtype=np.float64)
    FN = np.sum(w[np.logical_and(y_true_pos, y_pred_neg)], dtype=np.float64)
    P=TP + FN; N=TN + FP

    # Compute and store TPR, TNR, FPR, and FNR for each subgroup of protected feature
    class_rate_dict['tpr'+'_'+ group]= TP / P
    class_rate_dict['tnr'+'_'+ group]= TN / N
    class_rate_dict['fpr'+'_'+ group]= FP / N
    class_rate_dict['fnr'+'_'+ group]= FN / P
    
    # True positive rate (recall) by subgroup)
    class_rate_dict['tpr'+'_'+ group]= TP / P
    
    # Accuracy by subgroup
    class_rate_dict['acc'+'_'+ group]= (TN + TP) / (P + N)
    
    # Balanced accuracy by subgroup
    class_rate_dict['bacc'+'_'+ group] = 0.5 * ( (TP / P) + (TN / N) )
    
    return class_rate_dict

