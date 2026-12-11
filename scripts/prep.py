import pandas as pd, numpy as np
from sklearn.preprocessing import PowerTransformer, StandardScaler
FEATS=['child_mort','exports','health','imports','income','inflation','life_expec','total_fer','gdpp']
def load():
    return pd.read_csv('/mnt/user-data/uploads/Country-data.csv')
def transform(df):
    X=df[FEATS].copy()
    pt=PowerTransformer(method='yeo-johnson',standardize=True)
    Z=pt.fit_transform(X)
    return pd.DataFrame(Z,columns=FEATS,index=df.index),pt
