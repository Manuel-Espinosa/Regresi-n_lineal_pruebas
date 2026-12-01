# COPIAR ESTA CELDA EN GOOGLE COLAB PARA EXPORTAR
# matrices comparables para TensorFlow y WebGPU.
!pip -q install ucimlrepo

import numpy as np
import pandas as pd
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from ucimlrepo import fetch_ucirepo

SEED=42

def export_dataset(name, X, y):
    X=X.reset_index(drop=True)
    y=pd.Series(y).reset_index(drop=True)
    Xtr,Xte,ytr,yte=train_test_split(X,y,test_size=0.20,random_state=SEED)

    sx=StandardScaler()
    sy=StandardScaler()
    Xtr_s=sx.fit_transform(Xtr).astype(np.float32)
    Xte_s=sx.transform(Xte).astype(np.float32)
    ytr_s=sy.fit_transform(ytr.to_numpy().reshape(-1,1)).astype(np.float32).ravel()
    yte_s=sy.transform(yte.to_numpy().reshape(-1,1)).astype(np.float32).ravel()

    # Exportar todas las filas del split; se pueden elegir prefijos para tamaños menores.
    train=np.column_stack([Xtr_s,ytr_s])
    test=np.column_stack([Xte_s,yte_s])
    pd.DataFrame(train).to_csv(f"{name}_train.csv",index=False,header=False)
    pd.DataFrame(test).to_csv(f"{name}_test.csv",index=False,header=False)
    print(name, "train:",train.shape,"test:",test.shape)

cal=fetch_california_housing()
export_dataset("california",pd.DataFrame(cal.data),pd.Series(cal.target))

uci=fetch_ucirepo(id=374)
Xa=uci.data.features.select_dtypes(include=[np.number]).copy()
ya=uci.data.targets.iloc[:,0]
Xa=Xa.replace([np.inf,-np.inf],np.nan)
valid=Xa.notna().all(axis=1)&ya.notna()
export_dataset("appliances",Xa.loc[valid].reset_index(drop=True),ya.loc[valid].reset_index(drop=True))

from google.colab import files
for name in ["california_train.csv","california_test.csv","appliances_train.csv","appliances_test.csv"]:
    files.download(name)
