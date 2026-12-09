# Fair-5: A practical framework for assessing fairness and addressing bias in healthcare AI

Authors: Ciel Burges ([@cielburges](https://github.com/cielburges)), Lei Luo ([@ReveRoyl](https://github.com/ReveRoyl)), Raquel Iniesta ([@raqini](https://github.com/raqini)).

This is the implementation of the **tutorial** described in the paper ***"Fair-5: A practical framework for assessing fairness and addressing bias in healthcare AI"***. A preprint is available at: https://doi.org/10.5281/zenodo.24979967

The paper proposes a practical five-step framework for systematically analysing protected features and assessing fairness and bias throughout the healthcare AI lifecycle. This Notebook contains the **analytical code and data** of the hypothetical case study given in the tutorial, which illustrates an **application of the Fair-5 framework** for fairness evaluation and bias mitigation in a healthcare context.

## The five-steps of Fair-5

* **STEP 1**. Defining relevant protected features.
* **STEP 2**. Exploratory data analysis of protected features and outcome distributions.
* **STEP 3**. Quantifying algorithmic bias based on protected features.
* **STEP 4**. Mitigating bias.
* **STEP 5**. Fairness assessment after deployment.


## Overview of the worked example

The **worked example** focuses on the development of a **machine learning model** predicting **coronary heart disease diagnosis** based on a set of demographic and clinical variables collected from hospital-admitted patients. In this fictitious hospital, this model would be deployed to **provide diagnostic support**, such that model predictions would be used to identify patients who likely have heart disease and flagged patients would then be provided with referrals to diagnostic tests and relevant care programmes.

## Data and data availability

This worked example in this notebook uses a **partially synthetic dataset** generated from a openly available, cleaned version of the *Heart Disease* dataset from the UCI Machine Learning Repository ([Janosi et al., 1989](https://doi.org/10.24432/C52P4X)), as found in the *heartdisease_tbl_df* dataset of the *CardioDataSets* R package ([Caceres Rossi, 2025](https://doi.org/10.32614/CRAN.package.CardioDataSets)).

Please note that the partially synthetic dataset was intentionally designed to exaggerate sex-related differences to create a clear teaching example in which the impact of inappropriate handling of protected characteristics on model fairness can be readily illustrated. The [./dataset](datasets) folder contains Python and R scripts used to create the partially synthetic dataset alongside the datasets for transparency and reproducibility.

## Additional comments

Note that the purpose of this example is not to develop a clinical prediction model for real-life applications but to underline the process of protected feature analysis. 

## References

Caceres Rossi, R. (2025). CardioDataSets: A Comprehensive Collection of Cardiovascular and Heart Disease Datasets (p. 0.2.0) [Data set]. https://doi.org/10.32614/CRAN.package.CardioDataSets. 

Janosi, A., Steinbrunn, W., Pfisterer, M., & Detrano, R. (1989). Heart Disease [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C52P4X.

Ciel Burges, Lei Luo, Christopher Cogley, Rupa Chilvers, Venet Osmani, Raquel Iniesta. Fair-5: A practical framework for assessing fairness and addressing bias in healthcare AI. Preprint available at: https://doi.org/10.5281/zenodo.24979967

