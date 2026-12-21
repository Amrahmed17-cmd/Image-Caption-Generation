import torch
import torch.nn as nn
from torchvision import models as tv_models

from models.attention import BahdanauAttention
from preprocessing.vocab import START_IDX


class EncoderCNN(nn.Module):
    def __init__(self, name="resnet50", pretrained=True, fine_tune=False, enc_size=7):
        super().__init__()
        backbone = getattr(tv_models, name)(weights="DEFAULT" if pretrained else None)
        self.out_dim = backbone.fc.in_features
        self.body = nn.Sequential(*list(backbone.children())[:-2])
        self.pool = nn.AdaptiveAvgPool2d((enc_size, enc_size))
        self.fine_tune = fine_tune
        for p in self.body.parameters():
            p.requires_grad = fine_tune

    def forward(self, images):
        with torch.set_grad_enabled(self.fine_tune and torch.is_grad_enabled()):
            x = self.pool(self.body(images))
        return x.flatten(2).transpose(1, 2)


class MeanPoolAttention(nn.Module):
    def forward(self, features, hidden):
        n = features.size(1)
        alpha = features.new_full((features.size(0), n), 1.0 / n)
        return features.mean(dim=1), alpha


def build_attention(cfg, encoder_dim):
    if cfg.attention == "none":
        return MeanPoolAttention()
    if cfg.attention == "bahdanau":
        return BahdanauAttention(encoder_dim, cfg.decoder_dim, cfg.attention_dim)
    raise ValueError(f"Unknown attention type: {cfg.attention}")


class DecoderRNN(nn.Module):
    def __init__(self, vocab_size, encoder_dim, embed_dim, decoder_dim, attention, dropout=0.5):
        super().__init__()
        self.vocab_size = vocab_size
        self.attention = attention
        self.embedding = nn.Embedding(vocab_size, embed_dim)
        self.lstm = nn.LSTMCell(embed_dim + encoder_dim, decoder_dim)
        self.init_h = nn.Linear(encoder_dim, decoder_dim)
        self.init_c = nn.Linear(encoder_dim, decoder_dim)
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(decoder_dim, vocab_size)

    def init_state(self, features):
        mean = features.mean(dim=1)
        return torch.tanh(self.init_h(mean)), torch.tanh(self.init_c(mean))

    def step(self, word_ids, features, state):
        h, c = state
        context, alpha = self.attention(features, h)
        x = torch.cat([self.embedding(word_ids), context], dim=1)
        h, c = self.lstm(x, (h, c))
        logits = self.fc(self.dropout(h))
        return logits, (h, c), alpha

    def forward(self, features, captions):
        B, T = captions.shape
        steps = T - 1
        state = self.init_state(features)
        logits = features.new_zeros(B, steps, self.vocab_size)
        alphas = features.new_zeros(B, steps, features.size(1))
        for t in range(steps):
            logits[:, t], state, alphas[:, t] = self.step(captions[:, t], features, state)
        return logits, alphas


class CaptionModel(nn.Module):
    def __init__(self, cfg, vocab_size):
        super().__init__()
        self.cfg = cfg
        self.encoder = EncoderCNN(cfg.encoder_name, cfg.pretrained, cfg.fine_tune_encoder)
        attention = build_attention(cfg, self.encoder.out_dim)
        self.decoder = DecoderRNN(vocab_size, self.encoder.out_dim, cfg.embed_dim,
                                  cfg.decoder_dim, attention, cfg.dropout)

    def train(self, mode=True):
        super().train(mode)
        if not self.cfg.fine_tune_encoder:
            self.encoder.eval()
        return self

    def forward(self, images, captions):
        return self.decoder(self.encoder(images), captions)

    @torch.no_grad()
    def generate(self, images, max_len=None):
        max_len = max_len or self.cfg.max_caption_len
        feats = self.encoder(images)
        state = self.decoder.init_state(feats)
        words = torch.full((feats.size(0),), START_IDX, dtype=torch.long, device=feats.device)
        tokens, alphas = [], []
        for _ in range(max_len):
            logits, state, alpha = self.decoder.step(words, feats, state)
            words = logits.argmax(dim=1)
            tokens.append(words)
            alphas.append(alpha)
        return torch.stack(tokens, dim=1), torch.stack(alphas, dim=1)
