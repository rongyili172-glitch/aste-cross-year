# Separating sentence reuse from cross-year transfer in aspect sentiment triplet extraction

The 2016 restaurant training set contains 258 of the 322 test sentences from 2015, with all 384 annotated triplets intact. The core experiments measure how much this overlap contributes to gains from pooling data across years.

## Audit the data

Use Python 3.12. The audit downloads and verifies [ASTE-Data-V2](https://github.com/xuuuluuu/SemEval-Triplet-data/tree/d0df6600b259b6114de23cc5047c7e776cd89750/ASTE-Data-V2-EMNLP2020) and [MiniConGTS D1](https://github.com/qiaosun22/MiniConGTS/tree/5e935bf025562ae188dc8542e5940b08f2036823/data/D1) on CPU.

```bash
python -m pip install -r requirements.txt
python run.py audit
```

In `results/audit/`, see `overlap.csv` for split counts and `pairs.csv` for the matched replacements.

## Train and evaluate

Install PyTorch 2.5.0 with CUDA support. Training downloads DeBERTaV3-base for Span and RoBERTa-base for Grid. The full schedule includes 576 training runs.

```bash
python -m pip install -r requirements-train.txt
python run.py train
```

Run `python run.py evaluate` to rescore completed runs. In `results/analysis/`, see `years_summary.csv` for cross-year pooling and `effects.csv` for matched replacements.
