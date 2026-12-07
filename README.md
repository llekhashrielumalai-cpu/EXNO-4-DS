# EXNO:4-DS
# AIM:
To read the given data and perform Feature Scaling and Feature Selection process and save the
data to a file.

# ALGORITHM:
STEP 1:Read the given Data.
STEP 2:Clean the Data Set using Data Cleaning Process.
STEP 3:Apply Feature Scaling for the feature in the data set.
STEP 4:Apply Feature Selection for the feature in the data set.
STEP 5:Save the data to the file.

# FEATURE SCALING:
1. Standard Scaler: It is also called Z-score normalization. It calculates the z-score of each value and replaces the value with the calculated Z-score. The features are then rescaled with x̄ =0 and σ=1
2. MinMaxScaler: It is also referred to as Normalization. The features are scaled between 0 and 1. Here, the mean value remains same as in Standardization, that is,0.
3. Maximum absolute scaling: Maximum absolute scaling scales the data to its maximum value; that is,it divides every observation by the maximum value of the variable.The result of the preceding transformation is a distribution in which the values vary approximately within the range of -1 to 1.
4. RobustScaler: RobustScaler transforms the feature vector by subtracting the median and then dividing by the interquartile range (75% value — 25% value).

# FEATURE SELECTION:
Feature selection is to find the best set of features that allows one to build useful models. Selecting the best features helps the model to perform well.
The feature selection techniques used are:
1.Filter Method
2.Wrapper Method
3.Embedded Method

# CODING AND OUTPUT:
       # INCLUDE YOUR CODING AND OUTPUT SCREENSHOTS HERE
```
import pandas as pd
import seaborn as sns

from sklearn.preprocessing import StandardScaler
from sklearn.feature_selection import RFE, SelectFromModel
from sklearn.linear_model import LogisticRegression

# 1. Load Titanic Dataset
data = sns.load_dataset('titanic')

# 2. Select all features and target
df = data.dropna(subset=['survived']).copy()

# Convert categorical columns into numerical columns
X = pd.get_dummies(
    df.drop('survived', axis=1),
    drop_first=True
)

y = df['survived']

# 3. Handle missing values
X = X.fillna(X.median())

# 4. Scale features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 5. RFE Feature Selection
model = LogisticRegression(max_iter=1000)

rfe = RFE(model, n_features_to_select=5)
rfe.fit(X_scaled, y)

print("RFE:", X.columns[rfe.get_support()].tolist())

# 6. L1 (Lasso) Feature Selection
lasso = SelectFromModel(
    LogisticRegression(penalty='l1',
                       solver='liblinear',
                       max_iter=1000)
)

lasso.fit(X_scaled, y)

print("L1 Selection:", X.columns[lasso.get_support()].tolist())

# 7. L2 (Ridge) Feature Selection
ridge = SelectFromModel(
    LogisticRegression(penalty='l2',
                       solver='liblinear',
                       max_iter=1000),
    threshold='median'
)

ridge.fit(X_scaled, y)

print("L2 Selection:", X.columns[ridge.get_support()].tolist())
```
<img width="499" height="560" alt="image" src="https://github.com/user-attachments/assets/66aa3c61-8f28-4f01-88c6-9c53e2893a9d" />

# RESULT:
       # INCLUDE YOUR RESULT HERE
Feature Scaling and Feature Selection process performed successfully
