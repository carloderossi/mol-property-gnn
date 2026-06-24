# baseline_xgboost.py
import mlflow
import xgboost as xgb
from rdkit import Chem
from rdkit.Chem import AllChem
from torch_geometric.datasets import MoleculeNet
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

def smiles_to_fp(smiles, radius=2, nBits=2048):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        return np.zeros((nBits,))
    fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius, nBits=nBits)
    return np.array(fp)

# Load ESOL Dataset via PyG's wrapper to keep data source consistent
dataset = MoleculeNet(root='data/ESOL', name='ESOL')
smiles_list = dataset.smiles
y = np.array([data.y.item() for data in dataset])

# Featurize
X = np.array([smiles_to_fp(s) for s in smiles_list])

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# MLflow Tracking
mlflow.set_experiment("Molecular_Property_Prediction")

with mlflow.start_run(run_name="Baseline_XGBoost"):
    model = xgb.XGBRegressor(n_estimators=100, max_depth=6, random_state=42)
    model.fit(X_train, y_train)
    
    preds = model.predict(X_test)
    rmse = np.sqrt(mean_squared_error(y_test, preds))
    r2 = r2_score(y_test, preds)
    
    print(f"XGBoost Baseline -> RMSE: {rmse:.4f}, R2: {r2:.4f}")
    
    # Log to MLflow
    # mlflow.log_params({"model_type": "XGBoost", "fingerprint": "Morgan", "radius": 2})
    mlflow.log_params({
        "Model": "XGBoost",
        "Input_Features": "MorganFP",
    })

    mlflow.log_metrics({"RMSE": rmse, "R2": r2})
    mlflow.xgboost.log_model(model, "model")