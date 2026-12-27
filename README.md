BERT4Rec in PyTorch
A clean, modular PyTorch implementation of BERT4Rec for sequential recommendation, evaluated on the MovieLens 100K dataset. This repository is one practical project in a broader learning and research path toward next-generation agentic recommender systems, whose proposed roadmap covers recommender-system foundations, LLM and agent engineering, and thesis research topics (project roadmap).
The original BERT4Rec paper introduces bidirectional self-attention and masked-item prediction for modeling user behavior sequences Sun et al., 2019. The metrics below describe this implementation's recorded run; they should be read in the context of its stated evaluation setup.
Architecture Overview
BERT4Rec adapts the Transformer encoder to sequential recommendation. Rather than encoding a user's history only from left to right, it uses bidirectional self-attention so a sequence position can draw on context from both sides. The original paper trains this representation with the Cloze objective: selected items are masked and the model predicts them from surrounding interactions Sun et al., 2019.
Item and positional embeddings: represent item identities and their positions in the sequence.
Bidirectional Transformer encoder: applies multi-head self-attention without a causal mask.
Masked-item prediction: trains the model to recover masked items from sequence context; at recommendation time, the target position is masked and candidate items can be ranked.
Project Structure
bert4rec_project/
├── data/
│   └── ml-100k/
│       └── u.data
├── src/
│   ├── __init__.py
│   ├── model.py          # BERT4Rec model and bidirectional Transformer
│   ├── dataset.py        # Sequence preparation and masking task
│   ├── train.py          # Training loop
│   └── evaluate.py       # Hit@10 and NDCG@10 evaluation
├── requirements.txt
├── .gitignore
└── README.md

The dataset is not tracked by Git when excluded by .gitignore; obtain MovieLens 100K separately and place u.data at the path expected by the training script.
Evaluation Results
The recorded run used MovieLens 100K with leave-one-out evaluation and 99 sampled negative items per user. The values below are the results supplied for this project; the evaluation protocol and implementation details affect how they compare with other reports.
MetricBest scoreEpochHit@100.43277NDCG@100.24075Final loss6.721610
Training progression
EpochLossHit@10NDCG@1017.41590.29590.153227.05700.37540.202736.86050.40620.227346.79620.42840.231656.76620.42740.240766.76610.42950.229876.73460.43270.233786.76370.42950.239896.75570.42420.2390106.72160.42210.2387
Quick Start
1. Create and activate a virtual environment
python -m venv venv
Set-ExecutionPolicy -Scope Process -ExecutionPolicy Bypass
.\venv\Scripts\Activate.ps1

The execution-policy command applies only to the current PowerShell process.
2. Install dependencies
pip install -r requirements.txt

3. Prepare the data and run
Place the MovieLens 100K u.data file where src/train.py expects it, then run:
python src/train.py

Author and Reference
Author
Reyhaneh Osouli · GitHub profile
Paper
The original paper is by Fei Sun, Jun Liu, Jian Wu, Changhua Pei, Xiao Lin, Wenwu Ou, and Peng Jiang. It appeared at the 28th ACM International Conference on Information and Knowledge Management (CIKM 2019), and its DOI is 10.1145/3357384.3357895 paper record.
@inproceedings{sun2019bert4rec,
  author    = {Fei Sun and Jun Liu and Jian Wu and Changhua Pei and Xiao Lin and Wenwu Ou and Peng Jiang},
  title     = {BERT4Rec: Sequential Recommendation with Bidirectional Encoder Representations from Transformer},
  booktitle = {Proceedings of the 28th ACM International Conference on Information and Knowledge Management},
  pages     = {1441--1450},
  year      = {2019},
  doi       = {10.1145/3357384.3357895}
}

The broader research direction on agentic recommender systems and its staged roadmap are described in the supplied project outline, Next-Generation Agentic Recommender Systems (pp. 1–4).
