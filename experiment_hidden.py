"""
How many neurons should the hidden layer have on the 100+ Spanish names?
Trains one model per size, tracks it with MLflow and picks the winner on dev.
The test split is only evaluated for the winner.

Usage (from this folder):
  python experiment_hidden.py
"""

import os
import torch
import mlflow
from makemore import build_vocab, build_dataset, split_words, build_model, train, evaluate, save_model

data = 'names_es_100.txt'
sizes = [50, 100, 200]

# same hyperparameters as mlflow_experiments.py, only n_hidden changes
block_size, n_embd, max_steps, batch_size, lr_decay_step, seed = 3, 10, 200000, 32, 150000, 2147483647

words = open(data, 'r', encoding='utf-8').read().splitlines()
stoi, itos = build_vocab(words)
train_words, dev_words, test_words = split_words(words)
Xtr, Ytr = build_dataset(train_words, stoi, block_size)
Xdev, Ydev = build_dataset(dev_words, stoi, block_size)
Xte, Yte = build_dataset(test_words, stoi, block_size)

mlflow.set_tracking_uri('sqlite:///mlflow.db')
mlflow.set_experiment('makemore')
os.makedirs('models', exist_ok=True)

results = []
for n_hidden in sizes:
  name = f'spanish_100_h{n_hidden}'
  with mlflow.start_run(run_name=name) as run:
    g = torch.Generator().manual_seed(seed)
    config = dict(vocab_size=len(itos), block_size=block_size, n_embd=n_embd, n_hidden=n_hidden, n_layers=1, batchnorm=True)
    C, layers, parameters = build_model(**config, generator=g)

    mlflow.set_tag('data', data)
    mlflow.log_params(dict(n_hidden=n_hidden, block_size=block_size, n_embd=n_embd, max_steps=max_steps,
                           batch_size=batch_size, lr_decay_step=lr_decay_step, seed=seed,
                           n_parameters=sum(p.nelement() for p in parameters)))

    print('---', name, flush=True)
    lossi = train(C, layers, parameters, Xtr, Ytr, max_steps=max_steps, batch_size=batch_size, lr_decay_step=lr_decay_step, generator=g)
    curve = 10 ** torch.tensor(lossi) # lossi is in log10
    for i in range(0, len(curve), 1000):
      mlflow.log_metric('batch_loss', curve[i:i+1000].mean().item(), step=i)

    train_loss, val_loss = evaluate(C, layers, Xtr, Ytr), evaluate(C, layers, Xdev, Ydev)
    mlflow.log_metrics(dict(train_loss=train_loss, val_loss=val_loss, train_val_gap=val_loss - train_loss))
    path = f'models/{name}.pt'
    save_model(path, C, layers, config, stoi)
    mlflow.log_artifact(path)
    results.append(dict(n_hidden=n_hidden, params=sum(p.nelement() for p in parameters), train=train_loss,
                        val=val_loss, run_id=run.info.run_id, model=(C, layers)))

print('\nn_hidden  params  train   dev     gap')
for r in results:
  print(f"{r['n_hidden']:8d}  {r['params']:6d}  {r['train']:.3f}   {r['val']:.3f}   {r['val'] - r['train']:.3f}")

best = min(results, key=lambda r: r['val'])
C, layers = best['model']
test_loss = evaluate(C, layers, Xte, Yte)
with mlflow.start_run(run_id=best['run_id']):
  mlflow.log_metric('test_loss', test_loss)
print(f"\nbest on dev: n_hidden={best['n_hidden']}, test loss {test_loss:.3f}")
