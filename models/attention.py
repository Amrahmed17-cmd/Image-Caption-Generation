"""Bahdanau (additive) attention over the CNN image regions.

Same interface as MeanPoolAttention in model.py, so it plugs straight into the decoder:
    context, alpha = attention(features [B,N,D], hidden [B,H])  ->  context [B,D], alpha [B,N]
"""
import torch
import torch.nn as nn


class BahdanauAttention(nn.Module):
    """score_i = v^T tanh(W_enc * feature_i + W_dec * hidden),  alpha = softmax(score)."""

    def __init__(self, encoder_dim, decoder_dim, attention_dim):
        super().__init__()
        self.encoder_att = nn.Linear(encoder_dim, attention_dim)   # projects each image region
        self.decoder_att = nn.Linear(decoder_dim, attention_dim)   # projects the LSTM hidden state
        self.full_att = nn.Linear(attention_dim, 1)                # one score per region

    def forward(self, features, hidden):
        enc = self.encoder_att(features)                          # [B, N, A]
        dec = self.decoder_att(hidden).unsqueeze(1)               # [B, 1, A]
        scores = self.full_att(torch.tanh(enc + dec)).squeeze(2)  # [B, N]
        alpha = torch.softmax(scores, dim=1)                      # weights sum to 1 over the regions
        context = (features * alpha.unsqueeze(2)).sum(dim=1)      # [B, D]
        return context, alpha
