import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

# 1. Get cleaned dataset
path = '../data/cleaned_csv'
df = pd.read_csv(path)
df = df.drop(columns=["Unnamed: 0"], errors="ignore")

# 2. Get train-test and validation splits
rstate = 1

def get_splits():
    X = df.drop(columns=['FT'])
    y = df['FT']
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size = 0.2, random_state = rstate, stratify = y)

    cv = StratifiedKFold(n_splits = 5, shuffle = True, random_state = rstate)
    return X_train, X_test, y_train, y_test, cv

# 3. Build standardization pipeline to apply on each model
def std_pipeline(model):
    return Pipeline([('scaler', StandardScaler()), ('model', model)])
