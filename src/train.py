import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from dataset import load_data, BERTRecDataset
from model import BERT4Rec
from evaluate import evaluate

def train():
    data_path = "u.data"
    if not os.path.exists(data_path):
        print(f"Error: {data_path} not found!")
        return

    user_seqs, num_items = load_data(data_path)
    print(f"Loaded {len(user_seqs)} users and {num_items} items.")

    max_len = 50
    batch_size = 64
    epochs = 10
    lr = 0.001
    device = torch.device("cpu")

    dataset = BERTRecDataset(user_seqs, num_items, max_len=max_len)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model = BERT4Rec(num_items, max_len=max_len).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss(ignore_index=0)

    print("Starting training...")
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0

        for input_seq, labels in dataloader:
            input_seq = input_seq.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()
            logits = model(input_seq)
            
            # Reshape for loss calculation
            loss = criterion(logits.view(-1, num_items + 1), labels.view(-1))
            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        avg_loss = total_loss / len(dataloader)
        print(f"Epoch {epoch:02d}/{epochs:02d} - Loss: {avg_loss:.4f}")

        # Evaluation at each epoch
        hit10, ndcg10 = evaluate(model, user_seqs, num_items, max_len=max_len, device=device)
        print(f"       -> Eval: Hit@10 = {hit10:.4f}, NDCG@10 = {ndcg10:.4f}")

    os.makedirs("checkpoints", exist_ok=True)
    torch.save(model.state_dict(), "checkpoints/bert4rec_model.pt")
    print("Model saved to checkpoints/bert4rec_model.pt")

if __name__ == "__main__":
    train()
