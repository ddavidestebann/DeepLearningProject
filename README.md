# makemore: a character-level language model for names

Deep Learning course project by **David Aponte Monroy** and **Alejandro Parparcén**.

We rebuilt Andrej Karpathy's *makemore* following his lectures 1–3 ([Neural Networks: Zero to Hero](https://karpathy.ai/zero-to-hero.html)). The model reads 3 characters and predicts the next one; sampling from it one character at a time produces new names that were never in the data. On English names it reaches a **validation loss of 2.106**, down from 3.30 for an untrained model and 2.45 for a bigram table. We then trained it on Spanish names, tracked every run with MLflow, and ran a transformer on larger Spanish datasets as an extension.

## The model

```
3 characters  →  embedding C (27×10)  →  concat (30)  →  Linear 30→200  →  BatchNorm  →  Tanh  →  Linear 200→27  →  softmax
```

12,097 parameters. Kaiming initialization with the 5/3 tanh gain, output layer scaled by 0.1 so the first loss is about −log(1/27) = 3.30, no bias before BatchNorm. Trained with SGD for 200,000 steps, batch 32, learning rate 0.1 then 0.01 after step 150,000.

## How the loss went down

| Stage | Idea | Loss |
|---|---|---|
| Untrained | uniform guess over 27 characters | 3.296 |
| Bigram, counting (lecture 1) | 27×27 count table with add-one smoothing (train) | 2.454 |
| Bigram, neural net (lecture 1) | one-hot × weights, softmax, L2 penalty (train) | 2.483 |
| MLP, 2D embeddings (lecture 2) | 3-character context, learned embeddings (val, 30k steps) | 2.246 |
| MLP + BatchNorm (lecture 3) | initialization fixes and BatchNorm (val, 200k steps) | **2.106** |

## Results on English and Spanish

Same model and hyperparameters on every dataset. Splits are 80/10/10 by name with seed 42. Each run is scored on its own dev and test sets, so losses are comparable within a dataset, not across languages.

| Run | Names | Train | Dev | Test | Dev − train |
|---|---|---|---|---|---|
| English (`names.txt`) | 32,033 | 2.064 | 2.106 | 2.105 | 0.04 |
| Spanish, all (`names_es.txt`) | 16,623 | 2.095 | 2.206 | 2.203 | 0.11 |
| Spanish, 100+ holders (`names_es_100.txt`) | 6,372 | 1.884 | 2.182 | 2.208 | 0.30 |

With only 6,372 names the model overfits: the dev − train gap is 0.30 against 0.04 in English. We tested whether a smaller hidden layer would help (`experiment_hidden.py`). It did not: dev loss was 2.230 with 50 neurons, 2.207 with 100 and 2.182 with 200, so 200 stays.

Sample Spanish names: *rosa, domira, sanda, jerema, izael, kenda, haidaya*.

## Repository layout

| File | What it is |
|---|---|
| `makemore.py` | Our reimplementation of lectures 1–3: data, `Linear` / `BatchNorm1d` / `Tanh` layers, training, evaluation, sampling, save/load. Running it trains the English model. |
| `makemore_project.ipynb` | Notebook walking through the stages above, from bigram counts to the MLP |
| `test_makemore.py` | 21 unit tests: data shapes, vocabulary, layer statistics, initial loss, BatchNorm train/eval behaviour, reproducible sampling, save/load, trained-model quality |
| `prepare_names_es.py` | Downloads the Spanish INE first-name lists and writes `names_es.txt` and `names_es_100.txt` |
| `experiment_es.py` | Trains the same model on a Spanish file without touching the English model |
| `mlflow_experiments.py` | Runs English, Spanish-all and Spanish-100 and logs parameters, loss curves, final losses, models and samples to MLflow |
| `experiment_hidden.py` | Compares 50, 100 and 200 hidden neurons on the Spanish-100 data, picks the best on dev, evaluates test once |
| `names.txt`, `names_es.txt`, `names_es_100.txt` | Datasets, one lowercase name per line |
| `makemore_model.pt`, `models/` | Trained models |
| `mlflow.db`, `mlruns/` | MLflow tracking data |
| `extension_transformer/` | Extension: Karpathy's reference `makemore.py` (MIT licence, unmodified) with a transformer on larger Spanish datasets |
| `final_report.md`, `makemore_deck_animated.pptx` | Report and presentation |

## How to run

Requires Python 3 with PyTorch; MLflow only for the tracking scripts.

```bash
pip install torch mlflow

python makemore.py                  # train the English model (a few minutes on CPU) and print samples
python -m unittest test_makemore    # run the 21 tests

python prepare_names_es.py          # build the Spanish name files (once)
python mlflow_experiments.py        # English and Spanish runs, tracked in MLflow
python experiment_hidden.py         # hidden-layer size experiment

mlflow ui --backend-store-uri sqlite:///mlflow.db   # then open http://127.0.0.1:5000
```

## Extension: a transformer on more Spanish data

Karpathy's reference script trained with a bigram, an MLP and a GPT-style transformer (4 layers, 4 heads, 64 dimensions, 0.20M parameters) on Spanish INE names and surnames and on names from Argentina's historical registry. Best results:

| Run | Data | Train | Test (best) |
|---|---|---|---|
| MLP | 17,541 names | 2.118 | 2.164 |
| Transformer | 17,541 names | 1.817 | 2.087 |
| Transformer | 24,136 surnames | 1.992 | 2.103 |
| Transformer | 26,993 names, accents stripped | 1.887 | 2.031 |

On the small set (6,268 names) the transformer overfits (train 1.68, test 2.16); with more names it beats the MLP. Restoring accents gave a worse test loss (2.066), so keeping ñ and stripping accents worked better. Full results and discussion are in `final_report.md`.

## Contributions

| Member | Work |
|---|---|
| David Aponte Monroy | Reimplementation of lectures 1–3 (notebook and `makemore.py`), unit tests, Spanish INE experiments, MLflow tracking, hidden-layer experiment |
| Alejandro Parparcén | Transformer extension, Spain and Argentina names and surnames datasets, extension runs, challenges and backprop analysis, presentation |

## References

- Karpathy, A. *Neural Networks: Zero to Hero*, makemore lectures 1–3; [github.com/karpathy/makemore](https://github.com/karpathy/makemore) (MIT).
- Bengio, Y. et al. (2003). A Neural Probabilistic Language Model. *JMLR* 3.
- Ioffe, S. and Szegedy, C. (2015). Batch Normalization. *ICML*.
- He, K. et al. (2015). Delving Deep into Rectifiers.
- Vaswani, A. et al. (2017). Attention Is All You Need.
- Spanish names: [marcboquet/spanish-names](https://github.com/marcboquet/spanish-names) (INE); Argentina: datos.gob.ar first-names registry.
