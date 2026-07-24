# Title: Creating the partially synthetic heart disease dataset
# Author: Ciel Burges
# Started: 26/06/2026

# Import libraries
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import OneHotEncoder
from imblearn.over_sampling import SMOTENC
from sklearn.preprocessing import LabelEncoder

# Load heartdisease_tbl_df dataset (from from R package CardioDataSets)
data = pd.read_csv("heartdisease_tbl_df.csv")

print("The shape of the Heart Disease dataset is : ", data.shape)

# Check for missing values (none)
data.isnull().sum()

# ---------------------------------------------------------------------------------------------------------------
# Data cleaning
# ---------------------------------------------------------------------------------------------------------------

# Create deep copy so that original dataset unaffected
cardio = data.copy()

# Recode binary variables as numeric
cardio['Sex_Male'] = cardio['Sex'].apply(lambda x: 1 if x == 'Male' else 0)
cardio['HighBloodSugar'] = cardio['BloodSugar'].apply(lambda x: 1 if x == True else 0)
cardio['ExerciseInducedAngina'] = cardio['ExerciseInducedAngina'].apply(lambda x: 1 if x == 'Yes' else 0)
cardio['HeartDisease'] = cardio['HeartDisease'].apply(lambda x: 1 if x == 'Yes' else 0)

# One hot encoding of categorical variable
encoder = OneHotEncoder(handle_unknown='ignore', sparse_output = False) 

# Selecting the columns to be one hot encoded
ohe_cols = ['ChestPain']

# One hot encoding the categorical columns of the dataframes
ohe = encoder.fit_transform(cardio[ohe_cols])

# Getting the new names of the columns
col_names = encoder.get_feature_names_out(ohe_cols)

# Turning the encoded columns into dataframes
ohe_df = pd.DataFrame(ohe, columns=col_names, index=cardio.index)

# Save clean dataset
cardio_clean = cardio.copy()
cardio_clean.drop(['ChestPain', 'BloodSugar', 'Sex'], axis=1, inplace=True)
cardio_clean = pd.concat([ohe_df, cardio_clean], axis=1)

# Number of participants per outcome class: 164 no heart disease, 139 heart disease
print(cardio_clean['HeartDisease'].value_counts())

# Overview sex variable: 206 (68%) men and 97 (32%) women
print(cardio_clean['Sex_Male'].value_counts())
print(cardio_clean['Sex_Male'].value_counts(normalize=True))

# Check sex by heart disease outcome: create cross-table to display (im)balance
print(cardio_clean[["Sex_Male", "HeartDisease"]].groupby("Sex_Male").value_counts(normalize=True))
print(cardio_clean[["Sex_Male", "HeartDisease"]].groupby("Sex_Male").value_counts())

# ORIGINAL CROSS TAB
# Sex_Male  HeartDisease
# 0         0                72
#           1                25
# 1         1               114
#           0                92

# Sex_Male  HeartDisease
# 0         0               0.742268
#           1               0.257732
# 1         1               0.553398
#           0               0.446602


# ---------------------------------------------------------------------------------------------------------------
# Intentional subgroup oversampling using SMOTE
# --------------------------------------------------------------------------------------------------------------- 

# Aim: oversample both male patients with HeartDisease==1 and female patients with HeartDisease==0

# Make copy of subset before oversampling
df_enc = cardio_clean.copy()

# Define categorical variables for SMOTENC
categorical = ['ChestPain_Asymptomatic', 'ChestPain_Atypical angina','ChestPain_Non-anginal pain', 
               'ChestPain_Typical angina', 'ExerciseInducedAngina', 'Sex_Male','HighBloodSugar']


# Function to generate a compound target label for SMOTENC to only oversample specific subgroups
#   0: female, HeartDisease==0
#   1: female, HeartDisease==1
#   2: male,   HeartDisease==0
#   3: male,   HeartDisease==1 

def make_compound_label(row):
    if row["Sex_Male"] == 1 and row["HeartDisease" ] == 1:
        return 3
    elif row["Sex_Male"] == 1 and row["HeartDisease" ] == 0:
        return 2
    elif row["Sex_Male"] != 1 and row["HeartDisease" ] == 1:
        return 1
    else:
        return 0

# Apply compound label function to generate compound label
compound_y = df_enc.apply(make_compound_label, axis=1)

# Build feature matrix
X_smote = df_enc.copy()   

# Indices of categorical columns inside X for SMOTENC
all_cols = list(X_smote.columns)
cat_indices = [all_cols.index(c) for c in categorical if c in all_cols]
print(cat_indices)

# Present size of compound_y==3 subgroup (male patients with heart disease)
group3_current = (compound_y == 3).sum() 

# Target size of compound_y==3 subgroup, where 0.5 = male_with_HD / all patients
group3_target = int(np.round(0.5 * (len(df_enc) - group3_current) / (1 - 0.5)))

print(f"Target count for (male patients, HeartDisease==1): "
      f"{group3_current} → {group3_target}")

# Present size of compound_y==0 subgroup (female patients without heart disease)
group0_current = (compound_y == 0).sum() 

# Target size of compound_y==0 subgroup, where ~0.26 = female_no_HD in analysis dataset
# increase from 72 to 110 
group0_target = 110

print(f"Target count for (female patients, HeartDisease==0): "
      f"{group0_current} → {group0_target}")

# Define sampling strategy
sampling_strategy = {
    0: group0_target,                # oversample
    1: (compound_y == 1).sum(),      # unchanged
    2: (compound_y == 2).sum(),      # unchanged
    3: group3_target                 # oversample to desired count
}

# Apply SMOTENC to oversample subgroups of interest
smote = SMOTENC(
    categorical_features=cat_indices,
    sampling_strategy=sampling_strategy,
    random_state=42,
    k_neighbors=5
)

# Fit and resample with SMOTE
X_res, y_res = smote.fit_resample(X_smote, compound_y)

# Put dataframe back together
df_resampled = pd.DataFrame(X_res, columns=all_cols)
df_resampled.head()

print(df_resampled.shape) # 416, 12

# Cross-tabulation after oversampling
print(df_resampled[["Sex_Male", "HeartDisease"]].groupby("Sex_Male").value_counts()) 

# Sex_Male  HeartDisease
# 0         0               110
#           1                25
# 1         1               189
#           0                92

# Save newly created, partly synthetic dataset
df_resampled.to_csv("heartdisease_synth.csv", index=False)




