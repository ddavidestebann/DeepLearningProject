---
title: "makemore: A Character-Level Language Model for Names"
author: "David Aponte Monroy · Alejandro Parparcén · December 8, 2026"
---

# 1. Introduction

A character-level language model predicts the next character from the characters before it. Trained on names, it learns which letter sequences are likely, and sampling from it produces new names that sound real but were never in the data. We rebuilt Andrej Karpathy's *makemore* following lectures 1–3 and reached a validation loss of 2.106 on English names, down from 3.30 for an untrained model and 2.45 for a bigram table. We then added Spanish-name experiments, a bonus transformer extension, and MLflow tracking.

Two code bases are involved, and we keep them apart. `makemore.py` in the group repo is **our own reimplementation** of lectures 1–3 (David). The extension in Section 5 runs **Karpathy's reference `makemore.py` (MIT licence), unmodified**, on new datasets (Alejandro); our work there is the data, the runs, the tracking and the analysis.

# 2. Data

- **English:** `names.txt`, 32,033 lowercase names. Vocabulary: 26 letters plus `.`, a start/end token (index 0), with `stoi`/`itos` dictionaries.
- **Examples:** a sliding window of 3 characters; *emma* gives `...→e, ..e→m, .em→m, emm→a, mma→.`
- **Splits:** shuffled with seed 42, split 80/10/10: train 182,625 examples, dev 22,655, test 22,866. Train updates the weights, dev compares configurations, test is used once for the final number.
- **Spanish (David):** Spain's national statistics office (INE) first names (`marcboquet/spanish-names`), compound names split, lowercase letters only; the vocabulary grows to 28 with ñ. `names_es.txt` has 16,623 names (held by 20+ people), `names_es_100.txt` has 6,372 (100+ people).
- **Spanish for the extension (Alejandro):** 6,268 INE names (100+ holders); 17,541 names combining INE (20+) with Argentina's historical first-names registry 1922–2015 (300+ registrations, accents and ñ kept); and 24,136 INE surnames.

# 3. Model progression (lectures 1–3) and implementation

Each lecture adds one idea, and each idea lowers the loss (notebook `makemore_project.ipynb` for stages 1–4, `makemore.py` for stage 5).

| Stage | Idea | Loss |
|--------------|-----------------------------------|-----|
| Untrained | uniform guess over 27 characters, −log(1/27) | 3.296 |
| Bigram, counting (L1) | 27×27 count table, Laplace smoothing (train split) | 2.454 |
| Bigram, neural net (L1) | one-hot × 27×27 weights, softmax, L2 penalty as smoothing (train, 200 steps) | 2.483 |
| MLP, 2D embeddings (L2) | 3-character context, learned embeddings, tanh layer (val, 30k steps) | 2.246 |
| MLP + BatchNorm (L3) | Kaiming/5/3 initialization, output layer ×0.1, BatchNorm (val, 200k steps) | **2.106** |

In the 2D embedding the vowels cluster together, so characters that behave alike end up close. The initialization makes the first loss 3.30 instead of a confident wrong guess, and the 5/3 gain divided by √fan_in keeps tanh from saturating.

`makemore.py` puts the lecture-3 model into small functions in Karpathy's style (2-space indent, `stoi`/`itos`, seeded generator `g`):

| Part | Functions | What it does |
|---------|--------------------|-----------------------------|
| Data | `load_words`, `build_vocab`, `build_dataset`, `split_words` | names, vocabulary, (X, Y) tensors, 80/10/10 split |
| Layers | `Linear`, `BatchNorm1d`, `Tanh` | hand-written layers with `__call__` and `parameters()` |
| Model | `build_model`, `forward` | embedding C (27×10) → Linear (30→200) → BatchNorm → Tanh → Linear (200→27); 12,097 parameters |
| Training | `set_training`, `train`, `evaluate`, `sample` | SGD, batches of 32, 200,000 steps, lr 0.1 then 0.01; per-split loss; name generation |
| Storage | `save_model`, `load_model` | weights, BatchNorm statistics and vocabulary |

`test_makemore.py` holds **21 unit tests** (data shapes, vocabulary, layer statistics, initial loss, BatchNorm train/eval behaviour, reproducible sampling, saving/loading); all 21 pass. `mlflow_experiments.py` runs each configuration and logs hyperparameters, data file, loss curve, final losses, the trained model and 30 sampled names to **MLflow**; every run reproduced the losses of the standalone scripts. `prepare_names_es.py` builds the Spanish files.

# 4. Results on English and Spanish

Same model and hyperparameters on each dataset; each run is scored on its own dev and test sets, so the table shows how well each model fits its own data, not which language is easier.

| Run | Names | Train loss | Val loss | Test loss | Val − train |
|---|---|---|---|---|---|
| English | 32,033 | 2.064 | 2.106 | 2.105 | 0.04 |
| Spanish, all | 16,623 | 2.095 | 2.206 | 2.203 | 0.11 |
| Spanish, 100+ | 6,372 | 1.884 | 2.182 | 2.208 | 0.30 |

The dev split caught overfitting: with 6,372 names the train loss falls to 1.884 while validation stays at 2.182, a gap of 0.30 against 0.04 in English. Spanish samples: *rosa, domira, sanda, jerema, izael, kenda, haidaya*. Names such as *zhouaharline* still appear because the INE lists include foreign residents; filtering by frequency cut the data by 62% but did not remove them.

# 5. Extension: a transformer and more Spanish data

For the bonus we ran Karpathy's reference `makemore.py` (unmodified; MIT licence kept in the repo) with a bigram, an MLP and a GPT-style transformer (4 layers, 4 heads, 64 dimensions, 0.20M parameters). Settings: batch 32, AdamW, learning rate 5e-4, embedding size 64, 4,000 steps on the small set and 8,000 on the larger ones. Note that the MLP in Karpathy's script concatenates 16 character slots, whereas our own MLP uses 3. "Test (best)" is the lowest test loss seen during training.

| Run | Data | Train | Test (best) |
|----------|----------|-----|-------|
| Bigram | 6,268 names | 2.587 | 2.596 |
| MLP | 6,268 names | 2.033 | 2.158 |
| Transformer | 6,268 names | 1.680 | 2.163 (2.125) |
| MLP | 17,541 names | 2.118 | 2.164 |
| Transformer | 17,541 names | 1.817 | 2.092 (2.087) |
| Transformer | 24,136 surnames | 1.992 | 2.110 (2.103) |
| Transformer, 10,000 steps | 26,993 names, accents stripped | 1.887 | 2.031 |
| Transformer, 10,000 steps | 26,993 names, accents restored | 1.906 | 2.066 |

![Train (dashed) and test (solid) loss on 6,268 Spanish names. The transformer's training loss keeps falling while its test loss stalls.](loss_curves.png){width=52%}

- **Overfitting.** On 6,268 names the transformer reaches train 1.68 but test 2.16 (gap 0.48). With 3× the names the gap falls to 0.28 and the transformer beats the MLP, 2.087 against 2.164.
- **More data keeps helping.** Best test loss falls from 2.125 (6,268 names) to 2.087 (17,541) and 2.031 (26,993, adding Argentine names with 20+ registrations). Each run is scored on its own split, so the trend matters more than the exact gaps.
- **Accents.** Spain's lists carry no accents; Argentina's registry does, but mostly writes names without them. Restoring the accented spelling where the registry has it (adrián, josé, maría) gives 33 characters instead of 27, but only 1.7% of names carry an accent. Test loss rises to 2.066, and in about 300 samples only 8 had an accent, some well placed (seán, natalí) and some not (francislaó). Keeping ñ and stripping accents is the better choice for this data.
- **Context matters.** The bigram (2.60) produces mostly unpronounceable names; longer context brings the MLP to 2.16. The bigram had not converged at 4,000 steps, since 5e-4 is small for a single lookup table.
- **Samples** (top-k 5). Names: arsemilia, anisela, salamar, elison, raidal, samua. Surnames: santabrian, caravila, arechan, mendren, moroza, casarru.

All eight runs are logged to MLflow (losses per step, parameters, model weights), alongside David's runs.

# 6. Challenges and lessons

- **BatchNorm** was the hardest part. The batch mean and variance tie every example together, so each input receives gradient through three paths (directly, through the mean, through the variance). The layer also behaves differently at inference, where running statistics replace batch statistics.
- **Deriving gradients by hand.** A gradient always has the same shape as its variable; a forward broadcast becomes a sum backward; matrix-multiply gradients can be rebuilt from shapes alone; checking each step against autograd catches mistakes early.
- **Saturated tanh and initialization.** Saturated units pass almost no gradient; badly scaled weights give a first loss far above 3.3 and a hockey-stick curve. Fixes: scale by gain/√fan_in, shrink the last layer, BatchNorm. Initialization mattered more than BatchNorm in our one-hidden-layer network.
- **Reading diagnostic plots:** activation and gradient histograms and update-to-data ratios show what the network does internally.
- **Typical pitfalls:** `=` instead of `+=` when accumulating gradients, not zeroing gradients, forgetting the `/n` of a mean loss, using tanh's input instead of its output in the derivative, using batch statistics at inference.

**Next steps:** dropout or smaller models against overfitting on small sets, longer contexts, and filtering names by origin rather than frequency.

# 7. Group contributions

| Member | Contribution |
|------|----------------------------|
| David Aponte Monroy | Reimplementation of lectures 1–3 (notebook and `makemore.py`), 21 unit tests, Spanish INE experiment, MLflow tracking script |
| Alejandro Parparcén | Transformer extension, Spain and Argentina names and surnames datasets, extension runs tracked in MLflow, challenges and backprop analysis, presentation deck |

# 8. References

- Karpathy, A. *Neural Networks: Zero to Hero*, makemore lectures 1–3; `github.com/karpathy/makemore` (MIT).
- Bengio, Y. et al. (2003). A Neural Probabilistic Language Model. *JMLR* 3.
- Ioffe, S. and Szegedy, C. (2015). Batch Normalization. *ICML*.
- He, K. et al. (2015). Delving Deep into Rectifiers.
- Vaswani, A. et al. (2017). Attention Is All You Need.
- `marcboquet/spanish-names` (INE lists); datos.gob.ar first-names registry; MLflow.
