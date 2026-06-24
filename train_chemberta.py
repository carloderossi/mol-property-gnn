import torch
import mlflow
from transformers import AutoTokenizer, AutoModel
from torch.utils.data import Dataset, DataLoader
from sklearn.metrics import mean_squared_error, r2_score
from torch.nn.utils.rnn import pad_sequence
import numpy as np
from torch import nn
from torch_geometric.datasets import MoleculeNet

# -----------------------------
# Device (Intel Arc)
# -----------------------------
device = torch.device("xpu" if torch.xpu.is_available() else "cpu")
print("Using device:", device)

# -----------------------------
# Load ESOL (SMILES + labels)
# -----------------------------
raw_dataset = MoleculeNet(root="data/ESOL", name="ESOL")
smiles_list = [d.smiles for d in raw_dataset]
labels = [float(d.y) for d in raw_dataset]

# -----------------------------
# Tokenizer + Pretrained Model
# -----------------------------
MODEL_NAME = "seyonec/ChemBERTa-zinc-base-v1"
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
encoder = AutoModel.from_pretrained(MODEL_NAME).to(device)

# Freeze encoder weights
for param in encoder.parameters():
    param.requires_grad = False

# -----------------------------
# Dataset
# -----------------------------
class ChemDataset(Dataset):
    def __init__(self, smiles, labels):
        self.smiles = smiles
        self.labels = labels

    def __len__(self):
        return len(self.smiles)

    def __getitem__(self, idx):
        text = self.smiles[idx]
        y = torch.tensor(self.labels[idx], dtype=torch.float32)
        tokens = tokenizer(text, return_tensors="pt", truncation=True, padding=False)
        return tokens["input_ids"].squeeze(0), tokens["attention_mask"].squeeze(0), y

def collate_fn(batch):
    input_ids = [item[0] for item in batch]
    masks = [item[1] for item in batch]
    labels = torch.stack([item[2] for item in batch])

    input_ids = pad_sequence(input_ids, batch_first=True, padding_value=tokenizer.pad_token_id)
    masks = pad_sequence(masks, batch_first=True, padding_value=0)

    return input_ids, masks, labels

# -----------------------------
# Train/Test Split
# -----------------------------
N = len(smiles_list)
train_size = int(0.8 * N)
test_size = N - train_size

train_dataset = ChemDataset(smiles_list[:train_size], labels[:train_size])
test_dataset = ChemDataset(smiles_list[train_size:], labels[train_size:])

train_loader = DataLoader(train_dataset, batch_size=16, shuffle=True, collate_fn=collate_fn)
test_loader = DataLoader(test_dataset, batch_size=16, shuffle=False, collate_fn=collate_fn)

# -----------------------------
# Regression Head
# -----------------------------
class ChemBERTaRegressor(nn.Module):
    def __init__(self, encoder):
        super().__init__()
        self.encoder = encoder
        hidden = encoder.config.hidden_size
        self.regressor = nn.Sequential(
            nn.Linear(hidden, 256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256, 1)
        )

    def forward(self, input_ids, attention_mask):
        out = self.encoder(input_ids=input_ids, attention_mask=attention_mask)
        cls = out.last_hidden_state[:, 0, :]  # CLS token
        return self.regressor(cls)

model = ChemBERTaRegressor(encoder).to(device)

optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4)
loss_fn = nn.MSELoss()

# -----------------------------
# Training Loop
# -----------------------------
mlflow.set_experiment("Molecular_Property_Prediction")

with mlflow.start_run(run_name="ChemBERTa_ESOL"):
    model.train()
    for epoch in range(1, 21):
        total_loss = 0
        for input_ids, masks, y in train_loader:
            input_ids = input_ids.to(device)
            masks = masks.to(device)
            y = y.to(device)

            optimizer.zero_grad()
            with torch.autocast(device_type="xpu"):
                preds = model(input_ids, masks).squeeze()
                loss = loss_fn(preds, y)

            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(y)

        print(f"Epoch {epoch:03d} | Train Loss: {total_loss / train_size:.4f}")

    # -----------------------------
    # Evaluation
    # -----------------------------
    model.eval()
    preds, targets = [], []
    with torch.no_grad():
        for input_ids, masks, y in test_loader:
            input_ids = input_ids.to(device)
            masks = masks.to(device)
            y = y.to(device)

            out = model(input_ids, masks).squeeze()
            preds.extend(out.cpu().numpy())
            targets.extend(y.cpu().numpy())

    rmse = np.sqrt(mean_squared_error(targets, preds))
    r2 = r2_score(targets, preds)

    print(f"\nChemBERTa -> RMSE: {rmse:.4f}, R2: {r2:.4f}")

    # mlflow.log_params({"model_type": "ChemBERTa", "epochs": 20, "lr": 2e-4})
    mlflow.log_params({
        "Model": "ChemBERTa",
        "Input_Features": "SMILES",
    })

    mlflow.log_metrics({"RMSE": rmse, "R2": r2})

    # Save using pickle (transformers cannot be exported with pt2)
    mlflow.pytorch.log_model(model, name="model", serialization_format="pickle")
