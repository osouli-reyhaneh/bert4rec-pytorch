import random
import numpy as np
import torch

def evaluate(model, user_seqs, num_items, max_len=50, device="cpu"):
    model.eval()
    hits = []
    ndcgs = []
    mask_token = num_items + 1

    with torch.no_grad():
        for user_id, items in user_seqs.items():
            if len(items) < 3:
                continue

            target_item = items[-1]
            history = items[:-1]

            # Append [mask] token at the end to predict the target item
            seq = history + [mask_token]
            if len(seq) > max_len:
                seq = seq[-max_len:]
            else:
                seq = [0] * (max_len - len(seq)) + seq

            input_seq = torch.tensor([seq], dtype=torch.long, device=device)

            logits = model(input_seq)
            # Take the logits at the mask position (last token)
            mask_logits = logits[0, -1, :].cpu().numpy()

            # 99 negative samples + 1 positive target
            user_items = set(items)
            negatives = []
            while len(negatives) < 99:
                neg = random.randint(1, num_items)
                if neg not in user_items:
                    negatives.append(neg)

            candidate_items = [target_item] + negatives
            candidate_scores = mask_logits[candidate_items]

            # Rank candidates in descending order
            ranked_indices = np.argsort(-candidate_scores)
            rank = np.where(ranked_indices == 0)[0][0]

            if rank < 10:
                hits.append(1.0)
                ndcgs.append(1.0 / np.log2(rank + 2))
            else:
                hits.append(0.0)
                ndcgs.append(0.0)

    hit10 = float(np.mean(hits))
    ndcg10 = float(np.mean(ndcgs))
    return hit10, ndcg10
