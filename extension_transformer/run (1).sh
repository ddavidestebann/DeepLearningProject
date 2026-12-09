# Extension: a transformer on more Spanish data (Alejandro)

Bonus part of the makemore project. The model code is **Andrej Karpathy's reference `makemore.py`** (MIT licence,
copied unmodified as `makemore_karpathy.py`, licence in `LICENSE_makemore`). Our work here is the datasets, the
runs, the tracking and the analysis.

## Data (`data/`)
| File | Words | Source |
|---|---|---|
| names_es.txt | 6,268 | Spain INE first names (github.com/marcboquet/spanish-names), held by 100+ people |
| names_es_big.txt | 17,541 | INE names (20+ people, compound names split) + Argentina's historical first-names registry 1922–2015 (datos.gob.ar, 300+ registrations), accents and ñ kept |
| surnames_es.txt | 24,136 | Spain INE surnames (same repo) |
| names_huge_noaccent.txt / names_huge_accent.txt | 26,993 | INE (20+) + Argentina (20+ registrations); accents stripped, or restored where Argentina's registry spells them (50+ registrations) |

## Results (`results/results.json`; loss = cross-entropy, lower is better)
| Run | Data | Steps | Train | Test (best) |
|---|---|---|---|---|
| Bigram | 6,268 names | 4,000 | 2.587 | 2.596 |
| MLP | 6,268 names | 4,000 | 2.033 | 2.158 |
| Transformer (4 layers, 4 heads, 64 dims, 0.20M params) | 6,268 names | 4,000 | 1.680 | 2.163 (2.125) |
| MLP | 17,541 names | 8,000 | 2.118 | 2.164 |
| Transformer | 17,541 names | 8,000 | 1.817 | 2.092 (2.087) |
| Transformer | 24,136 surnames | 8,000 | 1.992 | 2.110 (2.103) |
| Transformer | 26,993 names, accents stripped | 10,000 | 1.887 | 2.031 |
| Transformer | 26,993 names, accents restored | 10,000 | 1.906 | 2.066 |

- On 6,268 names the transformer **overfits** (train 1.68 vs test 2.16, gap 0.48).
- With 3× the names the gap falls to 0.28 and the transformer beats the MLP (2.087 vs 2.164).
- Sample new names (top-k 5): arsemilia, anisela, salamar, elison, raidal, samua. Surnames: santabrian, caravila, arechan, mendren, moroza, casarru.

The MLP in Karpathy's script concatenates all 16 character slots; the MLP in our own `makemore.py` uses 3.

## Reproduce
`./run.sh` (needs `torch` and `tensorboard`). All six runs were also logged to MLflow (losses per step, params, model
weights) in the presenter's local `experiments/mlflow.db`.
