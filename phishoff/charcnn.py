"""Character-level CNN domain classifier (PyTorch, CPU-friendly).

The domain is read as a sequence of characters; parallel convolutions of width 2-6 learn character patterns
(similar to n-grams, but with shared embeddings so similar-looking chunks generalise), max-pooled and fed to a small
dense head. Used as an extra base model next to the n-gram LR and Random Forest.
"""
from __future__ import annotations
import numpy as np
from .utils import normalize

ALPHABET = "abcdefghijklmnopqrstuvwxyz0123456789-._"
_CHAR = {c: i + 2 for i, c in enumerate(ALPHABET)}   # 0 = padding, 1 = unknown
MAX_LEN = 80


def encode(domains, max_len: int = MAX_LEN) -> np.ndarray:
    out = np.zeros((len(domains), max_len), dtype=np.int64)
    for i, d in enumerate(domains):
        s = normalize(d)[-max_len:]          # keep the right end: registrable name + suffix matter most
        out[i, :len(s)] = [_CHAR.get(c, 1) for c in s]
    return out


def _net(emb=48, filters=96, widths=(2, 3, 4, 5, 6), hidden=128, dropout=0.3):
    import torch
    from torch import nn

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            self.emb = nn.Embedding(len(ALPHABET) + 2, emb, padding_idx=0)
            self.convs = nn.ModuleList(nn.Conv1d(emb, filters, w, padding=w // 2) for w in widths)
            self.head = nn.Sequential(nn.Dropout(dropout), nn.Linear(filters * len(widths), hidden), nn.ReLU(),
                                      nn.Dropout(dropout), nn.Linear(hidden, 1))

        def forward(self, x):
            mask = (x > 0).unsqueeze(1)
            h = self.emb(x).transpose(1, 2)
            pooled = [torch.relu(c(h))[:, :, :x.shape[1]].masked_fill(~mask, -1e4).max(dim=2).values for c in self.convs]
            return self.head(torch.cat(pooled, 1)).squeeze(1)
    return Net()


class CharCNN:
    def __init__(self, epochs: int = 8, batch_size: int = 256, lr: float = 2e-3, seed: int = 42):
        self.epochs, self.batch_size, self.lr, self.seed = epochs, batch_size, lr, seed
        self.state = None

    def fit(self, domains, y, val_domains=None, val_y=None):
        import torch
        torch.manual_seed(self.seed); rng = np.random.default_rng(self.seed)
        net = _net(); opt = torch.optim.AdamW(net.parameters(), lr=self.lr, weight_decay=1e-4)
        Xt, yt = torch.from_numpy(encode(domains)), torch.tensor(np.asarray(y), dtype=torch.float32)
        pos = float(yt.mean()); lossf = torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor((1 - pos) / pos))
        steps = self.epochs * int(np.ceil(len(Xt) / self.batch_size))
        sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=self.lr, total_steps=steps)
        for ep in range(self.epochs):
            net.train(); order = torch.from_numpy(rng.permutation(len(Xt)))
            for i in range(0, len(Xt), self.batch_size):
                b = order[i:i + self.batch_size]
                opt.zero_grad(); loss = lossf(net(Xt[b]), yt[b]); loss.backward(); opt.step(); sched.step()
            if val_domains is not None:
                self.state = net.state_dict()
                acc = ((self.predict_proba(val_domains) >= 0.5) == np.asarray(val_y)).mean()
                print(f"  cnn epoch {ep+1}/{self.epochs} loss {loss.item():.3f} val acc@0.5 {acc:.4f}", flush=True)
        self.state = {k: v.clone() for k, v in net.state_dict().items()}
        return self

    def predict_proba(self, domains) -> np.ndarray:
        import torch
        net = _net(); net.load_state_dict(self.state); net.eval()
        X = torch.from_numpy(encode(domains)); out = []
        with torch.no_grad():
            for i in range(0, len(X), 2048):
                out.append(torch.sigmoid(net(X[i:i + 2048])).numpy())
        return np.concatenate(out) if out else np.zeros(0)
