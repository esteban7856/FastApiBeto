from transformers import AutoModel
import torch.nn as nn
import torch

# Debe coincidir con el usado en train/main
TOKENIZER_ID = "dccuchile/bert-base-spanish-wwm-cased"

class BETO_LSTM(nn.Module):
    def __init__(self, hidden_dim=256, num_classes=4, bidirectional=True, freeze_bert=True, dropout=0.2):
        super().__init__()
        self.bert = AutoModel.from_pretrained(TOKENIZER_ID)

        # Congelar BERT (útil si entrenaste la cabeza primero)
        if freeze_bert:
            for p in self.bert.parameters():
                p.requires_grad = False

        self.lstm = nn.LSTM(
            input_size=768,
            hidden_size=hidden_dim,
            batch_first=True,
            bidirectional=bidirectional
        )
        self.dropout = nn.Dropout(dropout)
        out_dim = hidden_dim * (2 if bidirectional else 1)
        self.fc = nn.Linear(out_dim, num_classes)

    def forward(self, input_ids, attention_mask):
        # Devolver LOGITS (sin softmax)
        outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
        seq = outputs.last_hidden_state  # [B, T, 768]
        lstm_out, _ = self.lstm(seq)     # [B, T, H*dir]

        # Último token real (no padding) usando attention_mask
        lengths = attention_mask.sum(dim=1)          # [B]
        last_idx = (lengths - 1).clamp(min=0)        # [B]
        batch_idx = torch.arange(lstm_out.size(0), device=lstm_out.device)
        last_hidden = lstm_out[batch_idx, last_idx, :]  # [B, H*dir]

        logits = self.fc(self.dropout(last_hidden))  # [B, num_classes]
        return logits
