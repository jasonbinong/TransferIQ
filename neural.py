"""Compare a fixed PyTorch MLP with frozen TransferIQ forecasts."""
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
from torch import nn

from cohort import features, load

ROOT = Path(__file__).resolve().parent


def fit_predict(train, test):
    x = torch.tensor([features(p) for p in train], dtype=torch.float32)
    z = torch.tensor([features(p) for p in test], dtype=torch.float32)
    mean, scale = x.mean(0), x.std(0, unbiased=False)
    if not torch.all(scale > 0):
        raise ValueError("Constant feature")
    target = torch.tensor([np.log(p['out']/p['cost']) for p in train], dtype=x.dtype)
    torch.manual_seed(17)
    model = nn.Sequential(nn.Linear(x.shape[1], 16), nn.ReLU(), nn.Linear(16, 1))
    opt = torch.optim.AdamW(model.parameters(), lr=0.01)
    for _ in range(100):
        opt.zero_grad()
        loss = nn.functional.mse_loss(model((x-mean)/scale).flatten(), target)
        loss.backward()
        opt.step()
    model.eval()
    with torch.no_grad():
        growth = model((z-mean)/scale).flatten().exp().numpy()
    return np.round(growth * [p['cost'] for p in test], 3)


def benchmark(data, frozen):
    rows = []
    for year in range(2022, 2026):
        train = [p for p in data if p['year'] < year and p['out'] is not None]
        test = [p for p in data if p['year'] == year]
        ref = frozen[str(year)]
        if len(train) != ref['n'] or len(test) != len(ref['players']):
            raise ValueError(f'Cohort size changed in {year}')
        for p, r in zip(test, ref['players'], strict=True):
            if any(p[k] != r[k] for k in p):
                raise ValueError(f'Snapshot mismatch in {year} for {p["id"]}')
        preds = fit_predict(train, test)
        for p, pred in zip(ref['players'], preds, strict=True):
            if p['out'] is not None:
                rows.append([f"{p['name']} / {year} / {p['id']}", p['out'], p['cost'],
                             p['forecast'], p['forest'], p['boost'], float(pred)])
    return rows


if __name__ == '__main__':
    torch.set_num_threads(1)
    rows = benchmark(load(sys.argv[1]), json.loads((ROOT/'forecasts.json').read_bytes()))
    header = ['player','Observed','Unchanged','Ridge','Forest','XGBoost','PyTorch']
    print(header[2:])
    for year in [2022, 2023, 2024, 2025, None]:
        a = np.array([r[1:] for r in rows if not year or f' / {year} / ' in r[0]])
        if not np.isfinite(a).all() or (a <= 0).any():
            raise ValueError('Invalid forecast')
        print(year or 'Pooled', len(a), np.abs(a[:,1:]-a[:, :1]).mean(0).round(3))
    with (ROOT/'neural.csv').open('w', newline='', encoding='utf8') as file:
        csv.writer(file).writerows([header, *rows])
