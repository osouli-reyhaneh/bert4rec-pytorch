# Bidirectional Sequential Recommendation with BERT4Rec in PyTorch

A clean, modular implementation of **BERT4Rec** (Bidirectional Encoder Representations from Transformers for Sequential Recommendation) in PyTorch, evaluated on the **MovieLens 100K** dataset.

Developed as part of foundational research in Sequential and Agentic Recommender Systems.

---

## Architecture Overview

BERT4Rec adapts the BERT architecture to sequential recommendation using bidirectional self-attention and the Cloze task (Masked Item Prediction):

- **Item & Positional Embedding:** Represents item IDs along with sequence position embeddings.
- **Bidirectional Transformer Encoder:** Employs multi-head self-attention without causal masking, capturing context from both left and right directions.
- **Cloze Task (Masked LM):** During training, a portion of sequence items is randomly masked and predicted. During inference, the target position is masked with `[mask]` to rank candidate items.

---

## Project Structure

bert4rec_project/
├── data/
│   └── ml-100k/
│       └── u.data
├── src/
│   ├── __init__.py
│   ├── model.py          # BERT4Rec architecture with Bidirectional Transformer
│   ├── dataset.py        # Sequence generation and Cloze masking task
│   ├── train.py          # Training loop with Cross-Entropy Loss
│   └── evaluate.py       # Evaluation metrics (Hit@10, NDCG@10)
├── requirements.txt
├── .gitignore
└── README.md

---

## Evaluation Results

Evaluated on the **MovieLens 100K** dataset using Leave-One-Out evaluation with 99 sampled negative items per user:

| Metric | Best Score | Epoch |
| :--- | :--- | :--- |
| **Hit@10** | **0.4327** | 7 |
| **NDCG@10** | **0.2407** | 5 |
| **Final Loss** | **6.7216** | 10 |

### Training Progression

| Epoch | Loss | Hit@10 | NDCG@10 |
| :---: | :---: | :---: | :---: |
| 1 | 7.4159 | 0.2959 | 0.1532 |
| 2 | 7.0570 | 0.3754 | 0.2027 |
| 3 | 6.8605 | 0.4062 | 0.2273 |
| 4 | 6.7962 | 0.4284 | 0.2316 |
| 5 | 6.7662 | 0.4274 | **0.2407** |
| 6 | 6.7661 | 0.4295 | 0.2298 |
| 7 | 6.7346 | **0.4327** | 0.2337 |
| 8 | 6.7637 | 0.4295 | 0.2398 |
| 9 | 6.7557 | 0.4242 | 0.2390 |
| 10 | **6.7216** | 0.4221 | 0.2387 |

---

## Quick Start

### 1. Setup Virtual Environment

python -m venv venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\venv\Scripts\activate

### 2. Install Dependencies

pip install -r requirements.txt

### 3. Run Training & Evaluation

python src/train.py

---

## Author

- **Reyhaneh Osouli** - [GitHub Profile](https://github.com/osouli-reyhaneh)

---

## Reference

@inproceedings{sun2019bert4rec,
  author    = {Fei Sun and Jun Liu and Jie Wu and Changhua Pei and Xiao Lin and Wenwu Ou and Peng Jiang},
  title     = {BERT4Rec: Sequential Recommendation with Bidirectional Encoder Representations from Transformer},
  booktitle = {Proceedings of the 28th ACM International Conference on Information and Knowledge Management (CIKM)},
  pages     = {1441--1450},
  year      = {2019},
  doi       = {10.1145/3357384.3357895}
}
