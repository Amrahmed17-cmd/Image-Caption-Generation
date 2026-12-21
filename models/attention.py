import torch
import torch.nn as nn


class BahdanauAttention(nn.Module):
    def __init__(self, encoder_dim, decoder_dim, attention_dim):
        super().__init__()
        self.encoder_att = nn.Linear(encoder_dim, attention_dim)
        self.decoder_att = nn.Linear(decoder_dim, attention_dim)
        self.full_att = nn.Linear(attention_dim, 1)

    def forward(self, features, hidden):
        enc = self.encoder_att(features)
        dec = self.decoder_att(hidden).unsqueeze(1)
        scores = self.full_att(torch.tanh(enc + dec)).squeeze(2)
        alpha = torch.softmax(scores, dim=1)
        context = (features * alpha.unsqueeze(2)).sum(dim=1)
        return context, alpha
