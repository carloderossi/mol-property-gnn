

# **Molecular Property Prediction Benchmark** <img src="images/logo.png" alt="Molecular Property Prediction Logo" width="200" /> 

## 🧪 Overview  
This project benchmarks multiple machine‑learning architectures for **molecular property prediction**, using the **ESOL** dataset (aqueous solubility).  
It compares:

- **XGBoost baseline** (Morgan fingerprints)  
- **Vanilla GCN** (PyTorch Geometric)  
- **BetterGCN** (deeper GCN with BatchNorm + Dropout)  
- **GINConv model** (more expressive graph network)  
- **ChemBERTa pretrained transformer** (SMILES‑based)

All experiments are tracked using **MLflow**, and all neural models run on **Intel Arc GPUs** via the PyTorch XPU backend.

---

## 🚀 Features  
- End‑to‑end training pipelines for 5 model families  
- Intel Arc GPU acceleration (PyTorch 2.7.1 + XPU)  
- Mixed‑precision training (`torch.autocast(device_type="xpu")`)  
- MLflow experiment tracking (params, metrics, artifacts)  
- Parallel coordinates visualization for model comparison  
- Clean separation of input feature types:
  - **MorganFP** (XGBoost)
  - **Graph** (GNNs)
  - **SMILES** (ChemBERTa)

---

## 📊 Models Compared  
| Model | Input Features | Notes |
|-------|----------------|-------|
| **XGBoost** | Morgan fingerprints | Strong classical baseline |
| **GCN** | Graph | Simple graph convolution |
| **BetterGCN** | Graph | Deeper, normalized, regularized |
| **GIN** | Graph | WL‑powerful graph network |
| **ChemBERTa** | SMILES | Pretrained transformer |

---

## 🧩 Dataset  
**ESOL (Delaney)** from MoleculeNet  
- ~1128 molecules  
- Regression target: log solubility  
- Provided as SMILES + graph structure  

---

## ⚙️ Installation  (Intel ARc XPU)
```bash
# IMPORTANT: Complete clean uninstall first
pip uninstall -y torch torchvision torchaudio intel-cmplr-lib-rt intel-cmplr-lib-ur intel-cmplr-lic-rt intel-sycl-rt pytorch-triton-xpu tcmlib umf intel-pti

# Fresh install with all Intel runtime dependencies
pip install torch==2.7.1+xpu torchvision==0.22.1+xpu torchaudio==2.7.1+xpu intel-cmplr-lib-rt intel-cmplr-lib-ur intel-cmplr-lic-rt intel-sycl-rt pytorch-triton-xpu tcmlib umf intel-pti --index-url https://download.pytorch.org/whl/xpu --extra-index-url https://pypi.org/simple

pip install torch_geometric

pip install rdkit xgboost mlflow scikit-learn pandas matplotlib

# for ChemBerta
pip install transformers rdkit-pypi    

```

---

## 🏎️ Running a Model  
Each model has its own training script:

```bash
python train_xgboost.py
python train_gcn.py
python train_gin.py
python train_gcn_v2.py
python train_chemberta.py
```

All runs automatically log to MLflow under the experiment:

```
Molecular_Property_Prediction
```

---

## 📈 Results Summary  
Below is a placeholder for the MLflow comparison screenshot.

### **📷 MLflow Comparison Screenshot**
![MLflow Comparison](images/mlflow_comparison.png)`

---

## 🧠 Key Insights  
- **XGBoost** remains a strong baseline on small datasets.  
- **Vanilla GCN** underperforms due to oversmoothing and limited expressiveness.  
- **BetterGCN** improves stability and accuracy.  
- **GIN** outperforms GCN variants thanks to WL‑level expressiveness.  
- **ChemBERTa** (pretrained transformer) is expected to deliver the best performance overall.

---

## 🖥️ Hardware  
All neural models run on:

- **Intel Arc GPU**  
- PyTorch 2.7.1 with native **XPU backend**  
- Mixed precision + fused optimizers  

---

## 📚 Project Structure  
```
.
├── train_xgboost.py
├── train_gnn.py
├── train_better_gnn.py
├── train_gin.py
├── train_chemberta.py
├── data/
├── models/
├── README.md
└── mlruns/
```

---

## 🧭 Next Steps  
- Add GraphTransformer (PyG)  
- Add GROVER or MolBERT pretrained models  
- Hyperparameter sweeps via MLflow  
- Deploy best model with FastAPI  

---
