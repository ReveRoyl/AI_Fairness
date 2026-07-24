#!/usr/bin/env python
# coding: utf-8

# In[ ]:


# Title: Functions to assess model fairness and performance and implement bias mitigation techniques
# Author: Ciel Burges
# Date: 26/06/2026

import numpy as np
from aif360.datasets import BinaryLabelDataset
from aif360.metrics import BinaryLabelDatasetMetric, ClassificationMetric
from functions import scoring
from functions import models
from aif360.algorithms.preprocessing import Reweighing
from aif360.algorithms.postprocessing.calibrated_eq_odds_postprocessing import CalibratedEqOddsPostprocessing
from aif360.algorithms.postprocessing import EqOddsPostprocessing

# ---------------------------------------------------------------------------------------------------------------
# Function to benchmark baseline model
# ---------------------------------------------------------------------------------------------------------------

def benchmark(X_train, y_train, X_test, y_test, cls_mdls, fitted_model, unprivileged_groups, privileged_groups,
              conditions, label_name, protected_attribute_name, protected_attribute_values, i, sup=[]):

    """
    Evaluates fairness and performance of baseline model
    """
    
    # Convert training set into BinaryLabelDataset for AIF360 functions
    train_ds = BinaryLabelDataset(df=X_train.join(y_train),
                                  label_names=[label_name],
                                  protected_attribute_names=[protected_attribute_name],
                                  favorable_label=1, unfavorable_label=0)
    
    # Convert test set into BinaryLabelDataset for AIF360 functions
    test_ds = BinaryLabelDataset(df=X_test.join(y_test),
                                 label_names=[label_name],
                                 protected_attribute_names=[protected_attribute_name],
                                 favorable_label=1, unfavorable_label=0)
    
    # Compute and store performance metrics in dict:
    # For AgeGroup protected feature: exclude new variable in performance metrics evaluation
    if sup:
        protected_index = [train_ds.feature_names.index(m) for m in sup]
        X_train_sup = np.delete(train_ds.features, protected_index, axis=1) # Suppress age group
        X_test_sup = np.delete(test_ds.features, protected_index, axis=1) # Suppress age group
        # Get performance and fairness metrics of baseline model
        cls_mdls['benchmark'+'_'+str(i)] = scoring.evaluate_class_mdl(fitted_model, X_train_sup, X_test_sup, y_train, y_test) 
    else:
        # For binary protected features which are predictors: Get performance and fairness metrics of baseline model
        cls_mdls['benchmark'+'_'+str(i)] = scoring.evaluate_class_mdl(fitted_model, X_train, X_test, y_train, y_test)
    
    # Prepare datasets for fairness metrics: define predicted labels and probabilities
    test_pred_ds = test_ds.copy(deepcopy=True)
    test_pred_ds.labels = cls_mdls['benchmark'+'_'+str(i)]['preds_test'].reshape(-1,1)
    test_pred_ds.scores = cls_mdls['benchmark'+'_'+str(i)]['probs_test'].reshape(-1,1)
    y_pred = cls_mdls['benchmark'+'_'+str(i)]['preds_test'].reshape(-1,1)
    
    # Get fairness metrics using previously defined function
    metrics_test_dict, metrics_test_cls = scoring.compute_aif_metrics(test_ds, test_pred_ds,
                                                              unprivileged_groups=unprivileged_groups, 
                                                              privileged_groups=privileged_groups)
    # Store fairness metrics in dict
    cls_mdls['benchmark'+'_'+str(i)].update(metrics_test_dict)
    
    # Calculate confusion matrix cells for subgroups (per protected feature)
    for j,k in enumerate(protected_attribute_values):
        globals()[f'per_{k}'] = scoring.performance_measures(X_test,y_test,y_pred,1,0,conditions[j],k)
        # Store subgroup performance metrics in dict
        cls_mdls['benchmark'+'_'+str(i)].update(globals()[f'per_{k}'])
    return cls_mdls

# ---------------------------------------------------------------------------------------------------------------
# Function to implement pre-processing bias mitigation technique: reweighing 
# ---------------------------------------------------------------------------------------------------------------

def reweighing(X_train, y_train, X_test, y_test, cls_mdls, unprivileged_groups, privileged_groups, conditions, label_name,
               protected_attribute_name, protected_attribute_values, i, model_func, random_state, sup=[]):

    """
    Implements AIF360 reweighing function and assesses fairness and performance of bias-mitigated model
    """
    
    # Convert training and test set into BinaryLabelDataset to use AIF360 fairness metrics and reweighing functions
    train_ds = BinaryLabelDataset(df=X_train.join(y_train), label_names=[label_name],
                                  protected_attribute_names=[protected_attribute_name],
                                  favorable_label=1, unfavorable_label=0)
    test_ds = BinaryLabelDataset(df=X_test.join(y_test), label_names=[label_name],
                                 protected_attribute_names=[protected_attribute_name],
                                 favorable_label=1, unfavorable_label=0)
    
    # Define reweighing function
    reweighter = Reweighing(unprivileged_groups=unprivileged_groups, privileged_groups=privileged_groups)
    
    # Fit reweighing function to training set to compute the weights 
    reweighter.fit(train_ds)
    
    # Apply computed weights to the training data (instance_weights added)
    train_rw_ds = reweighter.transform(train_ds)
    
    # For protected feature age (where age_group variable needs to be excluded from training), delete age_group
    if sup:
        # Delete age group columns (since not a predictor)
        protected_index = [train_ds.feature_names.index(m) for m in sup]
        X_train_sup = np.delete(train_rw_ds.features, protected_index, axis=1) # suppress age_group variable(s)
        X_test_sup = np.delete(test_ds.features, protected_index, axis=1) # suppress age_group variable(s)
        
        # Train model on reweighted training data: (X_train (without AgeGroup), y_train, sample_weight=instance_weights, random_state, i):
        model_opt = model_func(X_train_sup, train_rw_ds.labels.ravel(), train_rw_ds.instance_weights, random_state, i)
        
        # Store performance metrics
        cls_mdls['rw'+'_'+str(i)] = scoring.evaluate_class_mdl(model_opt, X_train_sup, X_test_sup, y_train, y_test)
    
    # For binary protected features, can directly fit model on train_ds 
    else:
        # Train model on reweighted training data
        model_opt = model_func(train_rw_ds.features, train_rw_ds.labels.ravel(), train_rw_ds.instance_weights, random_state, i)

        # Store performance metrics
        cls_mdls['rw'+'_'+str(i)] = scoring.evaluate_class_mdl(model_opt, train_rw_ds.features, test_ds.features, y_train, y_test)
    
    # Create new column for predicted labels in test set
    test_pred_ds = test_ds.copy(deepcopy=True)
    test_pred_ds.labels = cls_mdls['rw'+'_'+str(i)]['preds_test'].reshape(-1,1) 
    
    # Create new columns for predicted probabilities in test set
    test_pred_ds.scores = cls_mdls['rw'+'_'+str(i)]['probs_test'].reshape(-1,1)
    y_pred = cls_mdls['rw'+'_'+str(i)]['preds_test'].reshape(-1,1)
    
    # Get AIF fairness metrics
    metrics_test_dict, metrics_test_cls = scoring.compute_aif_metrics(test_ds, test_pred_ds, 
                                                                      unprivileged_groups=unprivileged_groups, 
                                                                      privileged_groups=privileged_groups)
    # Store fairness metrics
    cls_mdls['rw'+'_'+str(i)].update(metrics_test_dict)
    
    # Get TPR, FPR ... performance metrics per subgroup of protected feature
    for j,k in enumerate(protected_attribute_values):
        globals()[f'per_{k}'] = scoring.performance_measures(X_test, y_test, y_pred, 1, 0, conditions[j], k)
        # Store performance metrics by subgroup
        cls_mdls['rw'+'_'+str(i)].update(globals()[f'per_{k}'])
    return cls_mdls

# ---------------------------------------------------------------------------------------------------------------
# Function to implement post-processing bias mitigation technique: calibrated equalised odds post-processing
# ---------------------------------------------------------------------------------------------------------------

def cpp(X_train, y_train, X_test, y_test, cls_mdls, cls_cpp, fitted_model, unprivileged_groups, privileged_groups,
        conditions, label_name, protected_attribute_name, protected_attribute_values, i, random_state, sup=[]):
    
    """
    Implements AIF360 calibrated equalised odds function and assesses fairness and performance of bias-mitigated model
    """
    
    # Convert training and test set into BinaryLabelDataset to use AIF360 fairness metrics and reweighing functions
    train_ds = BinaryLabelDataset(df=X_train.join(y_train),label_names=[label_name],
                                  protected_attribute_names=[protected_attribute_name], 
                                  favorable_label=1, unfavorable_label=0)
    test_ds = BinaryLabelDataset(df=X_test.join(y_test), label_names=[label_name], 
                                 protected_attribute_names=[protected_attribute_name],
                                 favorable_label=1, unfavorable_label=0)
    
    # Compute and store performance metrics in dict:
    # For AgeGroup protected feature: exclude new variable in performance metrics evaluation
    if sup:
        protected_index = [train_ds.feature_names.index(m) for m in sup]
        X_train_sup = np.delete(train_ds.features, protected_index, axis=1) # Suppress age group
        X_test_sup = np.delete(test_ds.features, protected_index, axis=1) # Suppress age group
        # Get performance and fairness metrics of baseline model
        cls_mdls['benchmark'+'_'+str(i)] = scoring.evaluate_class_mdl(fitted_model, X_train_sup, X_test_sup, y_train, y_test) 
    else:
        # For binary protected features which are predictors: Get performance and fairness metrics of baseline model
        cls_mdls['benchmark'+'_'+str(i)] = scoring.evaluate_class_mdl(fitted_model, X_train, X_test, y_train, y_test)

    # Prepare datasets for fairness metrics: define predicted labels and probabilities
    test_pred_ds = test_ds.copy(deepcopy=True)
    test_pred_ds.labels = cls_mdls['benchmark'+'_'+str(i)]['preds_test'].reshape(-1,1)
    test_pred_ds.scores = cls_mdls['benchmark'+'_'+str(i)]['probs_test'].reshape(-1,1)
    
    # Define and apply CPP method: choose fnr as primary objective is recall
    cpp = CalibratedEqOddsPostprocessing(unprivileged_groups=unprivileged_groups, 
                                         privileged_groups=privileged_groups,
                                         cost_constraint="fnr", seed=random_state)
    cpp = cpp.fit(test_ds, test_pred_ds)
    test_pred_cpp_ds = cpp.predict(test_pred_ds)

    # Evaluate overall performance of model with CPP and store in additional dictionairy
    cls_cpp['cpp'+'_'+str(i)] = scoring.evaluate_class_metrics_mdl(test_pred_cpp_ds.scores, test_pred_cpp_ds.labels, y_test)

    # Prepare datasets for fairness metrics: define predicted labels
    y_pred = cls_cpp['cpp'+'_'+str(i)]['preds_test'].reshape(-1,1)

    # Get fairness metrics using previously defined function
    metrics_test_cpp_dict, _ = scoring.compute_aif_metrics(test_ds, test_pred_cpp_ds,
                                                           unprivileged_groups=unprivileged_groups,
                                                           privileged_groups=privileged_groups)
    cls_cpp['cpp'+'_'+str(i)].update(metrics_test_cpp_dict)

    # Get TPR, FPR ... performance metrics per subgroup of protected feature
    for j,k in enumerate(protected_attribute_values):
        globals()[f'per_{k}'] = scoring.performance_measures(X_test, y_test, y_pred, 1, 0, conditions[j], k)
        cls_cpp['cpp'+'_'+str(i)].update(globals()[f'per_{k}'])
    return cls_mdls,cls_cpp

    
# Note: The code of the benchmark, reweighing, and CPP functions were adapted from Dang et al. (2024), see 
# <https://github.com/ngoc-vien-dang/FairML-Depression/tree/main>

