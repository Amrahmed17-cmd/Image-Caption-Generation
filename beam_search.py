# beam_search.py
# Beam search decoding + a script to caption images from the command line.

import argparse
import os

import torch
import torch.nn.functional as F
from PIL import Image

from vocab import END_IDX, PAD_IDX, START_IDX, UNK_IDX

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


def norm_score(score, length, length_penalty):
    # divide by length so short captions don't always win
    return score / (max(length, 1) ** length_penalty)


def repeated_words(seq, n):
    # returns the words that would make an n-gram we already have in seq
    if n <= 0 or len(seq) < n - 1:
        return set()
    last = tuple(seq[len(seq) - (n - 1):]) if n > 1 else ()
    bad = set()
    for i in range(len(seq) - n + 1):
        if tuple(seq[i:i + n - 1]) == last:
            bad.add(seq[i + n - 1])
    return bad


@torch.no_grad()
def beam_search(model, image, beam_size=3, max_len=None, length_penalty=0.7,
                no_repeat_ngram=0, block_unk=True):
    """
    Beam search for a single image (tensor [1,3,H,W], already transformed).

    beam_size=1 is basically greedy.
    length_penalty: 0 = no normalization, 0.7 works well, 1 = average log prob
    no_repeat_ngram: 3 means no 3-word phrase can appear twice (0 = off)

    Returns a list of beams sorted best first. Each one is a dict with
    tokens, logprob, score and alphas (attention weights per word).
    """
    model.eval()
    if image.dim() == 3:
        image = image.unsqueeze(0)
    if max_len is None:
        max_len = model.cfg.max_caption_len
    k = max(1, int(beam_size))
    device = image.device

    feats = model.encoder(image)              # [1, 49, 2048]
    h, c = model.decoder.init_state(feats)

    # start with one beam, it becomes k beams after the first step
    seqs = [[]]
    alpha_list = [[]]
    scores = torch.zeros(1, device=device)
    words = torch.tensor([START_IDX], device=device)
    done = []

    for t in range(max_len):
        n = len(seqs)
        logits, (h, c), alpha = model.decoder.step(words, feats.expand(n, -1, -1), (h, c))
        logp = F.log_softmax(logits, dim=-1)

        # tokens we never want to generate
        logp[:, PAD_IDX] = -float("inf")
        logp[:, START_IDX] = -float("inf")
        if block_unk:
            logp[:, UNK_IDX] = -float("inf")
        if no_repeat_ngram > 0:
            for i in range(n):
                for w in repeated_words(seqs[i], no_repeat_ngram):
                    logp[i, w] = -float("inf")

        # on the last step the only option is <end>
        if t == max_len - 1:
            end_scores = logp[:, END_IDX].clone()
            logp[:] = -float("inf")
            logp[:, END_IDX] = end_scores

        vocab_size = logp.size(1)
        total = (scores.unsqueeze(1) + logp).view(-1)
        # take 2k in case some of them end here
        best, best_idx = total.topk(min(2 * k, total.numel()))

        new_seqs, new_alphas, new_scores, parents, next_words = [], [], [], [], []
        for s, idx in zip(best.tolist(), best_idx.tolist()):
            if s == -float("inf"):
                break
            b = idx // vocab_size
            w = idx % vocab_size
            if w == END_IDX:
                done.append({
                    "tokens": seqs[b],
                    "logprob": s,
                    "score": norm_score(s, len(seqs[b]) + 1, length_penalty),
                    "alphas": alpha_list[b] + [alpha[b]],
                })
            else:
                new_seqs.append(seqs[b] + [w])
                new_alphas.append(alpha_list[b] + [alpha[b]])
                new_scores.append(s)
                parents.append(b)
                next_words.append(w)
            if len(new_seqs) == k:
                break

        if len(new_seqs) == 0:
            break

        # stop early if nothing still running can beat what we already finished
        if len(done) >= k:
            best_done = max(d["score"] for d in done)
            best_running = max(norm_score(s, max_len, length_penalty) for s in new_scores)
            if best_done >= best_running:
                break

        idx = torch.tensor(parents, device=device)
        h, c = h[idx], c[idx]
        seqs = new_seqs
        alpha_list = new_alphas
        scores = torch.tensor(new_scores, device=device)
        words = torch.tensor(next_words, device=device)

    # if nothing hit <end>, just use whatever is still running
    if len(done) == 0:
        for s, sc, a in zip(seqs, scores.tolist(), alpha_list):
            done.append({"tokens": s, "logprob": sc,
                         "score": norm_score(sc, len(s), length_penalty), "alphas": a})

    done.sort(key=lambda d: d["score"], reverse=True)
    for d in done:
        d["alphas"] = torch.stack(d["alphas"]).cpu() if d["alphas"] else torch.empty(0)
    return done[:k]


def load_image(image, transform, device):
    # image can be a path or a PIL image
    if isinstance(image, str):
        image = Image.open(image)
    return transform(image.convert("RGB")).unsqueeze(0).to(device)


def caption_image_beam(model, vocab, image, transform, device, beam_size=3, max_len=None,
                       length_penalty=0.7, no_repeat_ngram=0):
    # same idea as caption_image in inference.py but with beam search
    x = load_image(image, transform, device)
    beams = beam_search(model, x, beam_size, max_len, length_penalty, no_repeat_ngram)
    for b in beams:
        b["caption"] = vocab.decode(b["tokens"])
    return beams[0]["caption"], beams


def get_image_paths(paths):
    out = []
    for p in paths:
        if os.path.isdir(p):
            for f in sorted(os.listdir(p)):
                if f.lower().endswith(IMAGE_EXTS):
                    out.append(os.path.join(p, f))
        else:
            out.append(p)
    return out


if __name__ == "__main__":
    from dataset import get_transforms
    from inference import caption_image
    from utils import get_device, load_for_inference

    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--image", required=True, nargs="+", help="image files or folders")
    parser.add_argument("--beam_size", type=int, default=3)
    parser.add_argument("--length_penalty", type=float, default=0.7)
    parser.add_argument("--no_repeat_ngram", type=int, default=0)
    parser.add_argument("--max_len", type=int, default=None)
    parser.add_argument("--top_n", type=int, default=1, help="how many captions to print")
    parser.add_argument("--compare", action="store_true", help="print the greedy caption too")
    parser.add_argument("--device", default="auto")
    args = parser.parse_args()

    device = get_device(args.device)
    model, vocab, cfg = load_for_inference(args.checkpoint, device)
    transform = get_transforms(cfg.image_size)["eval"]

    for path in get_image_paths(args.image):
        caption, beams = caption_image_beam(model, vocab, path, transform, device, args.beam_size,
                                            args.max_len, args.length_penalty, args.no_repeat_ngram)
        print("\n" + path)
        if args.compare:
            greedy, _ = caption_image(model, vocab, path, transform, device, args.max_len)
            print("  greedy:", greedy)
        print(f"  beam (k={args.beam_size}):", caption)
        for i in range(1, min(args.top_n, len(beams))):
            print(f"    {i + 1}. {beams[i]['caption']}  ({beams[i]['score']:.3f})")