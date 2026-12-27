import random
import torch
from torch.utils.data import Dataset
import pandas as pd

def load_data(file_path):
    names = ['user_id', 'item_id', 'rating', 'timestamp']
    df = pd.read_csv(file_path, sep='\t', names=names, engine='python')
    df = df.sort_values(by=['user_id', 'timestamp'])
    
    user_seqs = {}
    item_set = set()
    for user_id, group in df.groupby('user_id'):
        items = group['item_id'].tolist()
        if len(items) >= 3:
            user_seqs[user_id] = items
            item_set.update(items)
            
    num_items = max(item_set)
    return user_seqs, num_items

class BERTRecDataset(Dataset):
    def __init__(self, user_seqs, num_items, max_len=50, mask_prob=0.15):
        self.user_seqs = list(user_seqs.values())
        self.num_items = num_items
        self.max_len = max_len
        self.mask_prob = mask_prob
        self.mask_token = num_items + 1

    def __len__(self):
        return len(self.user_seqs)

    def __getitem__(self, index):
        seq = self.user_seqs[index][:-1] # train on all except the last test item
        
        # Truncate to max_len
        if len(seq) > self.max_len:
            seq = seq[-self.max_len:]
            
        input_seq = []
        labels = []
        
        for item in seq:
            prob = random.random()
            if prob < self.mask_prob:
                prob /= self.mask_prob
                if prob < 0.8:
                    input_seq.append(self.mask_token)
                elif prob < 0.9:
                    input_seq.append(random.randint(1, self.num_items))
                else:
                    input_seq.append(item)
                labels.append(item)
            else:
                input_seq.append(item)
                labels.append(0) # 0 means no loss computed
                
        # Padding
        pad_len = self.max_len - len(input_seq)
        input_seq = [0] * pad_len + input_seq
        labels = [0] * pad_len + labels
        
        return (
            torch.tensor(input_seq, dtype=torch.long),
            torch.tensor(labels, dtype=torch.long)
        )
