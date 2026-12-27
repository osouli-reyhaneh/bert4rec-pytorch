import torch
import torch.nn as nn
import math

class PositionalEmbedding(nn.Module):
    def __init__(self, max_len, d_model):
        super().__init__()
        self.pe = nn.Embedding(max_len, d_model)

    def forward(self, x):
        batch_size = x.size(0)
        seq_len = x.size(1)
        positions = torch.arange(seq_len, dtype=torch.long, device=x.device).unsqueeze(0).repeat(batch_size, 1)
        return self.pe(positions)

class BERT4Rec(nn.Module):
    def __init__(self, num_items, max_len=50, hidden_units=64, num_heads=2, num_layers=2, dropout_rate=0.2):
        super().__init__()
        self.num_items = num_items
        self.max_len = max_len
        self.hidden_units = hidden_units
        
        # num_items + 1: 0 for padding, 1..num_items for items, num_items + 1 for [mask] token
        self.mask_token = num_items + 1
        
        self.item_embedding = nn.Embedding(num_items + 2, hidden_units, padding_idx=0)
        self.pos_embedding = PositionalEmbedding(max_len, hidden_units)
        self.emb_dropout = nn.Dropout(dropout_rate)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=hidden_units,
            nhead=num_heads,
            dim_feedforward=hidden_units * 4,
            dropout=dropout_rate,
            activation="gelu",
            batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        self.ln = nn.LayerNorm(hidden_units)
        self.out = nn.Linear(hidden_units, num_items + 1)

    def forward(self, input_seq):
        # input_seq: (batch_size, max_len)
        padding_mask = (input_seq == 0)
        
        x = self.item_embedding(input_seq) + self.pos_embedding(input_seq)
        x = self.emb_dropout(x)
        
        # Bidirectional encoding without causal mask
        feat = self.transformer_encoder(x, src_key_padding_mask=padding_mask)
        feat = self.ln(feat)
        
        logits = self.out(feat) # (batch_size, max_len, num_items + 1)
        return logits
