import torch
import torch.nn as nn


class LSTMLanguageModel(nn.Module):
    def __init__(self, vocab_size, embedding_dim, hidden_dim, num_layers, dropout=0.5, tie_weights=True):
        super().__init__()

        self.hidden_dim = hidden_dim
        self.num_layers = num_layers

        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        self.drop = nn.Dropout(dropout)

        self.lstm = nn.LSTM(
            embedding_dim,
            hidden_dim,
            num_layers,
            dropout=dropout if num_layers > 1 else 0,
            batch_first=True
        )

        self.fc = nn.Linear(hidden_dim, vocab_size)

        if tie_weights:
            if hidden_dim != embedding_dim:
                raise ValueError("For tied weights, hidden_dim must equal embedding_dim.")
            self.fc.weight = self.embedding.weight

        self.init_weights()

    def init_weights(self):
        initrange = 0.1
        self.embedding.weight.data.uniform_(-initrange, initrange)
        self.fc.bias.data.zero_()
        self.fc.weight.data.uniform_(-initrange, initrange)

    def forward(self, x, hidden=None):
        embedded = self.drop(self.embedding(x))
        lstm_out, hidden = self.lstm(embedded, hidden)
        lstm_out = self.drop(lstm_out)
        logits = self.fc(lstm_out)
        return logits, hidden


def load_model(filepath, device):
    checkpoint = torch.load(filepath, map_location=device)

    model = LSTMLanguageModel(
        vocab_size=checkpoint["vocab_size"],
        embedding_dim=checkpoint["embedding_dim"],
        hidden_dim=checkpoint["hidden_dim"],
        num_layers=checkpoint["num_layers"],
        dropout=checkpoint.get("dropout", 0.5),
        tie_weights=checkpoint.get("tie_weights", True)
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    model.to(device)
    model.eval()

    return model, checkpoint["word2idx"], checkpoint["idx2word"], checkpoint["seq_length"]


def generate_text(model, start_text, word2idx, idx2word, seq_length, device,
                  max_length=50, temperature=0.5, top_k=10):
    if not start_text or not start_text.strip():
        raise ValueError("prompt must not be empty")

    if max_length < 1 or max_length > 300:
        raise ValueError("max_length must be between 1 and 300")

    if temperature <= 0 or temperature > 2:
        raise ValueError("temperature must be greater than 0 and less than or equal to 2")

    if top_k < 1 or top_k > 100:
        raise ValueError("top_k must be between 1 and 100")

    model.eval()

    prompt_words = start_text.lower().split()
    input_seq = [word2idx.get(word, word2idx["<UNK>"]) for word in prompt_words]
    generated = prompt_words.copy()

    unk_idx = word2idx["<UNK>"]
    pad_idx = word2idx["<PAD>"]

    with torch.no_grad():
        for _ in range(max_length):
            x = input_seq[-seq_length:]

            if len(x) < seq_length:
                x = [pad_idx] * (seq_length - len(x)) + x

            x = torch.tensor([x], dtype=torch.long).to(device)

            output, _ = model(x)
            logits = output[:, -1, :] / temperature
            probs = torch.softmax(logits, dim=-1).squeeze()

            probs[unk_idx] = 0
            probs[pad_idx] = 0
            probs = probs / probs.sum()

            top_k_probs, top_k_indices = torch.topk(probs, min(top_k, probs.size(-1)))
            filtered_probs = torch.zeros_like(probs)
            filtered_probs[top_k_indices] = top_k_probs
            probs = filtered_probs / filtered_probs.sum()

            next_idx = torch.multinomial(probs, 1).item()

            input_seq.append(next_idx)
            generated.append(idx2word[next_idx])

    return " ".join(generated)