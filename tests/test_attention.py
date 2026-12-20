"""Tests for the Bahdanau attention module and the attention decoder. No dataset and no internet needed.

    python -m unittest tests/test_attention.py -v
"""
import os
import sys
import unittest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for folder in ("", "models", "preprocessing", "inference"):
    sys.path.insert(0, os.path.join(ROOT, folder))   # the project uses flat imports (from model import ...)

import torch
import torch.nn as nn

from models.attention import BahdanauAttention
from models.attention_decoder import AttentionCaptionModel, AttentionDecoderRNN
from config import Config
from preprocessing.vocab import PAD_IDX, Vocabulary

B, N, D, H, A = 2, 49, 64, 32, 16          # batch, regions, encoder dim, decoder dim, attention dim


class TestBahdanauAttention(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.attention = BahdanauAttention(D, H, A)
        self.features = torch.randn(B, N, D)
        self.hidden = torch.randn(B, H)

    def test_output_shapes(self):
        context, alpha = self.attention(self.features, self.hidden)
        self.assertEqual(tuple(context.shape), (B, D))
        self.assertEqual(tuple(alpha.shape), (B, N))

    def test_weights_are_a_distribution(self):
        _, alpha = self.attention(self.features, self.hidden)
        self.assertTrue((alpha >= 0).all())
        self.assertTrue(torch.allclose(alpha.sum(dim=1), torch.ones(B), atol=1e-6))

    def test_context_is_weighted_sum_of_features(self):
        context, alpha = self.attention(self.features, self.hidden)
        expected = torch.bmm(alpha.unsqueeze(1), self.features).squeeze(1)
        self.assertTrue(torch.allclose(context, expected, atol=1e-5))

    def test_weights_depend_on_hidden_state(self):
        _, alpha1 = self.attention(self.features, self.hidden)
        _, alpha2 = self.attention(self.features, torch.randn(B, H))
        self.assertFalse(torch.allclose(alpha1, alpha2))

    def test_backpropagation(self):
        features = self.features.clone().requires_grad_()
        hidden = self.hidden.clone().requires_grad_()
        context, _ = self.attention(features, hidden)
        context.sum().backward()

        self.assertIsNotNone(features.grad)
        self.assertIsNotNone(hidden.grad)
        for name, p in self.attention.named_parameters():
            self.assertIsNotNone(p.grad, name)
            self.assertTrue(torch.isfinite(p.grad).all(), name)


class TestAttentionDecoder(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.vocab_size = 20
        self.decoder = AttentionDecoderRNN(self.vocab_size, D, embed_dim=8, decoder_dim=H, attention_dim=A)
        self.features = torch.randn(B, N, D)
        self.captions = torch.randint(0, self.vocab_size, (B, 6))

    def test_step_shapes(self):
        state = self.decoder.init_state(self.features)
        self.assertEqual(tuple(state[0].shape), (B, H))
        logits, (h, c), alpha = self.decoder.step(self.captions[:, 0], self.features, state)
        self.assertEqual(tuple(logits.shape), (B, self.vocab_size))
        self.assertEqual(tuple(h.shape), (B, H))
        self.assertEqual(tuple(c.shape), (B, H))
        self.assertEqual(tuple(alpha.shape), (B, N))

    def test_forward_shapes_and_weights(self):
        logits, alphas = self.decoder(self.features, self.captions)
        T = self.captions.size(1)
        self.assertEqual(tuple(logits.shape), (B, T - 1, self.vocab_size))
        self.assertEqual(tuple(alphas.shape), (B, T - 1, N))
        self.assertTrue(torch.allclose(alphas.sum(dim=2), torch.ones(B, T - 1), atol=1e-6))

    def test_backpropagation(self):
        logits, _ = self.decoder(self.features, self.captions)
        targets = self.captions[:, 1:]
        loss = nn.CrossEntropyLoss()(logits.reshape(-1, self.vocab_size), targets.reshape(-1))
        loss.backward()

        self.assertTrue(torch.isfinite(loss))
        for name, p in self.decoder.named_parameters():
            self.assertIsNotNone(p.grad, name)
        self.assertGreater(self.decoder.attention.encoder_att.weight.grad.abs().sum().item(), 0)


class TestAttentionCaptionModel(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(0)
        self.cfg = Config(pretrained=False, encoder_name="resnet18", attention="bahdanau", max_caption_len=8)
        self.vocab = Vocabulary.build(["a dog runs on the grass", "a man rides a horse"], min_freq=1)
        self.model = AttentionCaptionModel(self.cfg, len(self.vocab))
        self.images = torch.randn(2, 3, 224, 224)
        self.captions = torch.tensor([
            self.vocab.encode("a dog runs") + [PAD_IDX] * 2,
            self.vocab.encode("a man rides a horse"),
        ])

    def test_forward_and_backward(self):
        self.model.train()
        logits, alphas = self.model(self.images, self.captions)
        T = self.captions.size(1)
        self.assertEqual(tuple(logits.shape), (2, T - 1, len(self.vocab)))
        self.assertEqual(tuple(alphas.shape), (2, T - 1, 49))

        criterion = nn.CrossEntropyLoss(ignore_index=PAD_IDX)
        loss = criterion(logits.reshape(-1, len(self.vocab)), self.captions[:, 1:].reshape(-1))
        loss.backward()

        self.assertIsNotNone(self.model.decoder.attention.full_att.weight.grad)
        for p in self.model.encoder.parameters():   # encoder is frozen by default
            self.assertIsNone(p.grad)

    def test_generate_shapes(self):
        self.model.eval()
        tokens, alphas = self.model.generate(self.images)
        self.assertEqual(tuple(tokens.shape), (2, self.cfg.max_caption_len))
        self.assertEqual(tuple(alphas.shape), (2, self.cfg.max_caption_len, 49))
        self.assertIsInstance(self.vocab.decode(tokens[0].tolist()), str)

    def test_checkpoint_loads_into_caption_model(self):
        from model import CaptionModel   # what utils.load_for_inference() builds
        other = CaptionModel(self.cfg, len(self.vocab))
        other.load_state_dict(self.model.state_dict())

    def test_works_with_beam_search(self):
        from beam_search import beam_search
        beams = beam_search(self.model, self.images[:1], beam_size=2, max_len=5)
        self.assertGreater(len(beams), 0)
        self.assertEqual(beams[0]["alphas"].size(1), 49)


if __name__ == "__main__":
    unittest.main()
