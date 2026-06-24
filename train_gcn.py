# train_gnn.py
import torch
## import intel_extension_for_pytorch as ipex  # Initializes XPU backend
import mlflow
from mlflow.models.signature import ModelSignature
from mlflow.types import TensorSpec, Schema

import torch.nn.functional as F
from torch.utils.data import random_split
from torch_geometric.datasets import MoleculeNet
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GCNConv, global_mean_pool
from sklearn.metrics import mean_squared_error, r2_score
import numpy as np

# Setup Device (Intel Arc)
device = torch.device("xpu" if torch.xpu.is_available() else "cpu")
print(f"Using device: {device}")

# Load Data
dataset = MoleculeNet(root='data/ESOL', name='ESOL')
torch.manual_seed(42)
train_size = int(0.8 * len(dataset))
test_size = len(dataset) - train_size
train_dataset, test_dataset = random_split(dataset, [train_size, test_size])

train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
test_loader = DataLoader(test_dataset, batch_size=32, shuffle=False)

# Define Network
class GCNRegressor(torch.nn.Module):
    def __init__(self, num_node_features):
        super(GCNRegressor, self).__init__()
        self.conv1 = GCNConv(num_node_features, 64)
        self.conv2 = GCNConv(64, 128)
        self.conv3 = GCNConv(128, 64)
        self.fc = torch.nn.Linear(64, 1)

    def forward(self, data):
        x, edge_index, batch = data.x.float(), data.edge_index, data.batch
        
        # Graph Convolutions
        x = F.relu(self.conv1(x, edge_index))
        x = F.relu(self.conv2(x, edge_index))
        x = F.relu(self.conv3(x, edge_index))
        
        # Readout phase (Pooling graphs to fixed-size vectors)
        x = global_mean_pool(x, batch)
        
        return self.fc(x)

# XPU device
device = torch.device("xpu" if torch.xpu.is_available() else "cpu")
print(f"device={device}")

# Model → XPU → channels-last
model = GCNRegressor(dataset.num_node_features)
model = model.to(device).to(memory_format=torch.channels_last)

# Optimizer (fused=True is faster on XPU)
optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, fused=True)

# Training Loop
mlflow.set_experiment("Molecular_Property_Prediction")
with mlflow.start_run(run_name="Challenger_GCN"):
    
    model.train()
    for epoch in range(1, 61):
        loss_all = 0
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()

            # XPU mixed precision
            with torch.autocast(device_type="xpu"):
                out = model(batch)
                loss = F.mse_loss(out, batch.y.float())

            loss.backward()
            optimizer.step()
            loss_all += loss.item() * batch.num_graphs
        
        if epoch % 10 == 0:
            print(f"Epoch {epoch:03d} | Train Loss: {loss_all / len(train_dataset):.4f}")

    # Evaluation
    model.eval()
    all_preds, all_targets = [], []
    with torch.no_grad():
        for batch in test_loader:
            batch = batch.to(device)
            out = model(batch)
            all_preds.extend(out.cpu().numpy().flatten())
            all_targets.extend(batch.y.cpu().numpy().flatten())

    rmse = np.sqrt(mean_squared_error(all_targets, all_preds))
    r2 = r2_score(all_targets, all_preds)
    print(f"\nGCN Challenger -> RMSE: {rmse:.4f}, R2: {r2:.4f}")

    # Create an example batch for MLflow tracing
    # If `serialization_format` is set to 'pt2', then input_example is required. 
    # It must be a numpy array or torch tensor, or a tuple/list of numpy arrays or torch tensors. 
    # This is because 'pt2' is a traced-graph format: PyTorch traces the model graph by virtually executing model.forward with the provided example input.
    # example_batch = next(iter(test_loader))
    # example_batch = example_batch.to(device)

    # input_example = (
    #     example_batch.x.float(),
    #     example_batch.edge_index,
    #     example_batch.batch
    # )

    # input_schema = Schema([
    #     TensorSpec(name="x",          type=np.dtype(np.float32), shape=(-1, example_batch.x.size(1))),
    #     TensorSpec(name="edge_index", type=np.dtype(np.int64),   shape=(2, -1)),
    #     TensorSpec(name="batch",      type=np.dtype(np.int64),   shape=(-1,))
    # ])

    # signature = ModelSignature(inputs=input_schema)

    # Track metadata
    # mlflow.log_params({"model_type": "GCN", "epochs": 60, "lr": 0.001, "hardware": "Intel_Arc_GPU"})
    mlflow.log_params({
        "Model": "GCN",
        "Input_Features": "Graph",
    })
    mlflow.log_metrics({"RMSE": rmse, "R2": r2})
    mlflow.pytorch.log_model(
        model,
        name="model",
        serialization_format="pickle"
    )


