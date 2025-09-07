# sepsis_predictor.py
# Requirements: torch, sklearn, pandas, numpy, tqdm
# pip install torch sklearn pandas numpy tqdm shap

import os
import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score, average_precision_score
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

# ---------------------------
# Dataset: hourly sequences per patient
# ---------------------------
class HourlySepsisDataset(Dataset):
    def __init__(self, df, seq_len=24, feature_cols=None, label_col='label_6h'):
        """
        df: DataFrame with columns ['patient_id','hour',feature_cols..., label_6h]
        we will produce sliding sequences of length seq_len ending at each hour.
        """
        self.seq_len = seq_len
        self.feature_cols = feature_cols
        self.label_col = label_col

        # group by patient and build sequences
        self.samples = []  # list of (patient_id, end_idx)
        self.df = df
        self.p_groups = {}
        for pid, g in df.groupby('patient_id'):
            g = g.sort_values('hour').reset_index(drop=True)
            self.p_groups[pid] = g
            n = len(g)
            for end_idx in range(seq_len-1, n):
                self.samples.append((pid, end_idx))

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        pid, end_idx = self.samples[idx]
        g = self.p_groups[pid]
        seq = g.loc[end_idx-self.seq_len+1:end_idx, self.feature_cols].values.astype(np.float32)
        label = g.loc[end_idx, self.label_col]
        # mask for missing values: here naive - replace nan with 0 and provide mask
        mask = ~np.isnan(seq)
        seq = np.nan_to_num(seq, nan=0.0)
        return {
            'x': torch.tensor(seq),          # (seq_len, num_features)
            'mask': torch.tensor(mask.astype(np.float32)),
            'y': torch.tensor(label, dtype=torch.float32)
        }

# ---------------------------
# Simple Transformer Encoder for time-series
# ---------------------------
class TimeSeriesTransformer(nn.Module):
    def __init__(self, num_features, d_model=64, nhead=4, num_layers=2, seq_len=24, dropout=0.1):
        super().__init__()
        self.input_fc = nn.Linear(num_features, d_model)
        encoder_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dropout=dropout, batch_first=True)
        self.transformer = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Sequential(
            nn.Linear(d_model, d_model//2),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model//2, 1)
        )

    def forward(self, x, mask=None):
        # x: (B, seq_len, num_features)
        h = self.input_fc(x)              # (B, seq_len, d_model)
        # transformer accepts src_key_padding_mask where True = masked positions
        if mask is not None:
            # mask shape (B, seq_len, num_features) -> reduce to (B, seq_len)
            pad_mask = ~(mask.any(dim=-1).bool())  # True where padding
        else:
            pad_mask = None
        h = self.transformer(h, src_key_padding_mask=pad_mask)  # (B, seq_len, d_model)
        # pool over seq
        # transpose to (B, d_model, seq_len) for AdaptiveAvgPool1d
        h_t = h.transpose(1,2)
        pooled = self.pool(h_t).squeeze(-1)  # (B, d_model)
        logits = self.classifier(pooled).squeeze(-1)
        return logits

# ---------------------------
# Training / Evaluation utilities
# ---------------------------
def train_epoch(model, loader, opt, criterion, device):
    model.train()
    losses = []
    ys, ys_pred = [], []
    for batch in loader:
        x = batch['x'].to(device)
        mask = batch['mask'].to(device)
        y = batch['y'].to(device)
        opt.zero_grad()
        logits = model(x, mask)
        loss = criterion(logits, y)
        loss.backward()
        opt.step()
        losses.append(loss.item())
        ys.extend(y.detach().cpu().numpy().tolist())
        ys_pred.extend(torch.sigmoid(logits).detach().cpu().numpy().tolist())
    return np.mean(losses), ys, ys_pred

def eval_model(model, loader, device):
    model.eval()
    ys, ys_pred = [], []
    with torch.no_grad():
        for batch in loader:
            x = batch['x'].to(device)
            mask = batch['mask'].to(device)
            y = batch['y'].to(device)
            logits = model(x, mask)
            ys.extend(y.detach().cpu().numpy().tolist())
            ys_pred.extend(torch.sigmoid(logits).detach().cpu().numpy().tolist())
    y_arr = np.array(ys)
    pred_arr = np.array(ys_pred)
    auroc = roc_auc_score(y_arr, pred_arr) if len(np.unique(y_arr))>1 else np.nan
    auprc = average_precision_score(y_arr, pred_arr) if len(np.unique(y_arr))>1 else np.nan
    return {'auroc':auroc, 'auprc':auprc, 'y':y_arr, 'pred':pred_arr}

# ---------------------------
# Main: load CSV, create splits, train
# ---------------------------
def main():
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument('--data', default='data/hourly_features.csv')
    parser.add_argument('--seq_len', type=int, default=24)
    parser.add_argument('--batch', type=int, default=128)
    parser.add_argument('--epochs', type=int, default=12)
    args = parser.parse_args()

    df = pd.read_csv(args.data)
    # required columns: patient_id, hour, features..., label_6h
    label_col = 'label_6h'
    exclude = ['patient_id','hour',label_col]
    feature_cols = [c for c in df.columns if c not in exclude]
    print("Features:", feature_cols)

    # group kfold by patient to avoid leakage
    gkf = GroupKFold(n_splits=5)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    fold = 0
    for train_idx, val_idx in gkf.split(df, groups=df['patient_id']):
        fold += 1
        print("Fold", fold)
        train_df = df.loc[train_idx].reset_index(drop=True)
        val_df = df.loc[val_idx].reset_index(drop=True)

        train_ds = HourlySepsisDataset(train_df, seq_len=args.seq_len, feature_cols=feature_cols, label_col=label_col)
        val_ds = HourlySepsisDataset(val_df, seq_len=args.seq_len, feature_cols=feature_cols, label_col=label_col)

        train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, num_workers=2)
        val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, num_workers=2)

        model = TimeSeriesTransformer(num_features=len(feature_cols), seq_len=args.seq_len).to(device)
        opt = torch.optim.Adam(model.parameters(), lr=1e-3)
        criterion = nn.BCEWithLogitsLoss()

        best_auc = 0.0
        for epoch in range(1, args.epochs+1):
            loss, ytr, ypred_tr = train_epoch(model, train_loader, opt, criterion, device)
            metrics = eval_model(model, val_loader, device)
            print(f"Epoch {epoch} loss {loss:.4f} val AUROC {metrics['auroc']:.4f} AUPRC {metrics['auprc']:.4f}")
            if metrics['auroc'] > best_auc:
                best_auc = metrics['auroc']
                torch.save(model.state_dict(), f'model_fold{fold}.pt')
        print("Best val AUROC:", best_auc)

        # run only 1 fold in hackathon for speed
        break

if __name__ == '__main__':
    main()
