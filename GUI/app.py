import argparse
import base64
import csv
import io
import os
import sys
import time
from html import escape
from pathlib import Path
from uuid import uuid4

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import gradio as gr
import numpy as np
from PIL import Image

from datasets.dataset import get_transforms
from inference.beam_search import IMAGE_EXTS, caption_image_beam
from inference.inference import caption_image
from utils import get_device, load_for_inference

MAX_WORDS = 40
SMALL_WORDS = set("a an the in on of is are and with to at his her its their that".split())

THEME = gr.themes.Base(
    font=[gr.themes.GoogleFont("Figtree"), "Segoe UI", "system-ui", "sans-serif"],
    radius_size=gr.themes.sizes.radius_md,
).set(
    body_background_fill="#e8edf0",
    body_background_fill_dark="#11171c",
    body_text_color="#17212a",
    body_text_color_dark="#e6ecf0",
    body_text_color_subdued="#51606c",
    body_text_color_subdued_dark="#9aa9b4",
    background_fill_primary="#ffffff",
    background_fill_primary_dark="#1a2229",
    background_fill_secondary="#f3f6f8",
    background_fill_secondary_dark="#212b33",
    block_background_fill="#ffffff",
    block_background_fill_dark="#1a2229",
    block_border_width="0px",
    block_shadow="none",
    border_color_primary="#d3dbe1",
    border_color_primary_dark="#33404a",
    button_primary_background_fill="#ffc53d",
    button_primary_background_fill_dark="#ffc53d",
    button_primary_background_fill_hover="#ffb70a",
    button_primary_background_fill_hover_dark="#ffd36b",
    button_primary_text_color="#17212a",
    button_primary_text_color_dark="#17212a",
    slider_color="#c98a00",
    slider_color_dark="#ffc53d",
)

CSS = """
.gradio-container { max-width: 1240px !important; margin: 0 auto !important; }
#intro { padding: 12px 0 8px; }
#intro h1 { font-size: 2rem; font-weight: 700; letter-spacing: -0.02em; line-height: 1.15; margin: 0 0 6px; }
#intro p { color: var(--body-text-color-subdued); margin: 0; max-width: 70ch; font-size: 1rem; }
#result, #details { background: var(--block-background-fill); border-radius: 10px; padding: 24px; }

#examples .gallery { display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; }
#examples .gallery-item, #examples .gallery-item span, #examples .gallery-item .container { display: block; width: 100%; height: 100%; max-height: none; border: 0; }
#examples .gallery-item { aspect-ratio: 1; padding: 0; border-radius: 6px; overflow: hidden; }
#examples .gallery-item img { width: 100%; height: 100%; max-width: none; object-fit: cover; }
#examples .gallery-item:hover, #examples .gallery-item:focus-visible { outline: 3px solid #ffc53d; outline-offset: 1px; }

.empty { min-height: 420px; display: grid; place-content: center; text-align: center; gap: 6px; }
.empty b { font-size: 1.25rem; }
.empty span { color: var(--body-text-color-subdued); max-width: 38ch; }

.viewer .pick { position: absolute; opacity: 0; width: 1px; height: 1px; pointer-events: none; }
.viewer .stage { position: relative; width: fit-content; max-width: 100%; margin: 0 auto; border-radius: 8px; overflow: hidden; }
.viewer .stage img { display: block; max-width: 100%; max-height: 420px; margin: 0; }
.viewer .veil { position: absolute; inset: 0; background-size: 100% 100%; opacity: 0; transition: opacity .25s ease; }
.viewer .caption { margin: 22px 0 4px; font-size: clamp(1.5rem, 2.6vw, 2.1rem); font-weight: 600; line-height: 1.4;
  letter-spacing: -0.01em; text-align: center; text-wrap: balance; }
.viewer .caption label { cursor: pointer; padding: 1px 6px; border-radius: 6px; transition: background-color .15s; }
.viewer .caption label:hover { background: var(--background-fill-secondary); }
.viewer .hint { text-align: center; color: var(--body-text-color-subdued); font-size: .95rem; margin: 0 0 20px; }
.viewer .strip { display: grid; grid-template-columns: repeat(auto-fill, minmax(92px, 1fr)); gap: 12px; }
.viewer .frame { cursor: pointer; text-align: center; font-size: .95rem; }
.viewer .thumb { display: block; aspect-ratio: 1; border-radius: 6px; margin-bottom: 4px;
  background-size: 100% 100%; outline: 3px solid transparent; outline-offset: 2px; }
.viewer .frame:hover .thumb { outline-color: var(--border-color-primary); }

#details h3 { font-size: 1.05rem; font-weight: 600; margin: 0 0 6px; }
#details .greedy { font-size: 1.15rem; margin: 0 0 22px; }
#details table, #details tr { border: 0 !important; }
#details table { width: 100%; border-collapse: collapse; margin: 0; }
#details th { text-align: left; font-weight: 500; color: var(--body-text-color-subdued); }
#details th, #details td { padding: 8px 12px 8px 0; border: 0; border-bottom: 1px solid var(--border-color-primary); background: none; }
#details tr:last-child td { border-bottom: 0; }
#details .num { text-align: right; padding-right: 0; font-variant-numeric: tabular-nums; white-space: nowrap; }
#details .timing { color: var(--body-text-color-subdued); margin: 14px 0 0; font-size: .95rem; }
@media (max-width: 640px) { .viewer .strip { grid-template-columns: repeat(3, 1fr); } #result, #details { padding: 16px; } .empty { min-height: 220px; } }
@media (prefers-reduced-motion: reduce) { .viewer * { transition: none !important; } }
""" + "\n".join(
    f".viewer .w{i}:checked ~ .stage .m{i} {{ opacity: 1; }}"
    f".viewer .w{i}:checked ~ .caption .t{i} {{ background: #ffc53d; color: #17212a; }}"
    f".viewer .w{i}:checked ~ .strip .t{i} .thumb {{ outline-color: #ffc53d; }}"
    f".viewer .w{i}:focus-visible ~ .caption .t{i} {{ box-shadow: 0 0 0 3px var(--body-text-color); }}"
    for i in range(MAX_WORDS + 1)
)

EMPTY = """<div class="empty"><b>No photo yet</b>
<span>Upload one or pick an example, and the caption will appear here.</span></div>"""


def data_uri(image, fmt):
    buffer = io.BytesIO()
    image.save(buffer, fmt, quality=88)
    return f"data:image/{fmt.lower()};base64,{base64.b64encode(buffer.getvalue()).decode()}"


def attention_veil(alpha):
    size = int(alpha.numel() ** 0.5)
    a = alpha.reshape(size, size).numpy()
    a = (a - a.min()) / (a.max() - a.min() + 1e-8)
    a = np.asarray(Image.fromarray(a.astype(np.float32)).resize((112, 112), Image.BICUBIC)).clip(0, 1)
    veil = np.zeros((112, 112, 4), dtype=np.uint8)
    veil[..., :3] = (10, 16, 22)
    veil[..., 3] = ((1 - a) * 215).astype(np.uint8)
    return data_uri(Image.fromarray(veil, "RGBA"), "PNG")


def viewer_html(image, words, alphas, use_attention):
    photo = image.convert("RGB")
    photo.thumbnail((960, 960))
    uri = data_uri(photo, "JPEG")
    caption = escape(" ".join(words))
    if not use_attention or not words:
        return f"""<div class="viewer"><div class="stage"><img src="{uri}" alt="{caption}"></div>
<p class="caption">{caption or "No caption was generated"}</p></div>"""

    uid = uuid4().hex[:8]
    words = words[:MAX_WORDS]
    first = next((i for i, w in enumerate(words) if w not in SMALL_WORDS), 0)
    veils = [attention_veil(a) for a in alphas[:len(words)]]

    picks, layers, spans = [], [], []
    frames = [f'<label class="frame t{MAX_WORDS}" for="{uid}-{MAX_WORDS}">'
              f'<span class="thumb" style="background-image:var(--photo)"></span>whole photo</label>']
    for i, (word, veil) in enumerate(zip(words, veils)):
        word = escape(word)
        checked = " checked" if i == first else ""
        picks.append(f'<input type="radio" class="pick w{i}" name="{uid}" id="{uid}-{i}" aria-label="{word}"{checked}>')
        layers.append(f'<div class="veil m{i}" style="background-image:url({veil})"></div>')
        spans.append(f'<label class="t{i}" for="{uid}-{i}">{word}</label>')
        frames.append(f'<label class="frame t{i}" for="{uid}-{i}">'
                      f'<span class="thumb" style="background-image:url({veil}),var(--photo)"></span>{word}</label>')
    picks.append(f'<input type="radio" class="pick w{MAX_WORDS}" name="{uid}" id="{uid}-{MAX_WORDS}" aria-label="whole photo">')

    return f"""<div class="viewer" style="--photo:url({uri})">{"".join(picks)}
<div class="stage"><img src="{uri}" alt="{caption}">{"".join(layers)}</div>
<p class="caption">{" ".join(spans)}</p>
<p class="hint">Click a word. The bright area is where the model looked when it wrote it.</p>
<div class="strip">{"".join(frames)}</div></div>"""


def details_html(beams, beam_size, beam_ms, greedy, greedy_ms):
    timing = f"Beam search took {beam_ms:.0f} ms"
    html = ""
    if greedy is not None:
        same = " (same as beam search)" if greedy == beams[0]["caption"] else ""
        html += f'<h3>Greedy decoding</h3><p class="greedy">{escape(greedy)}{same}</p>'
        timing += f", greedy took {greedy_ms:.0f} ms"
    rows = "".join(f'<tr><td>{escape(b["caption"])}</td><td class="num">{b["score"]:.3f}</td></tr>' for b in beams)
    return html + f"""<h3>Best captions from beam search (width {beam_size})</h3>
<table><thead><tr><th>Caption</th><th class="num">Score</th></tr></thead><tbody>{rows}</tbody></table>
<p class="timing">Scores are length-adjusted log probabilities, so closer to 0 is better. {timing}.</p>"""


def example_photos(count=8):
    folder = ROOT / "examples"
    if folder.is_dir():
        return [str(folder / f) for f in sorted(os.listdir(folder)) if f.lower().endswith(IMAGE_EXTS)]
    test_csv = ROOT / "data" / "processed_text" / "splits" / "test.csv"
    if not test_csv.is_file():
        return []
    with open(test_csv, encoding="utf-8-sig", newline="") as file:
        names = list(dict.fromkeys(row["image"] for row in csv.DictReader(file)))
    paths = [ROOT / "data" / "images" / name for name in names[::max(1, len(names) // count)][:count]]
    return [str(path) for path in paths if path.is_file()]


def make_app(model, vocab, cfg, device):
    transform = get_transforms(cfg.image_size)["eval"]
    use_attention = cfg.attention != "none"

    def generate(image, beam_size, length_penalty, no_repeat, max_len, show_greedy):
        if image is None:
            return EMPTY, gr.update(value="", visible=False)
        no_repeat = 0 if no_repeat == "off" else int(no_repeat)

        start = time.time()
        _, beams = caption_image_beam(model, vocab, image, transform, device, int(beam_size),
                                      int(max_len), float(length_penalty), no_repeat)
        beam_ms = (time.time() - start) * 1000

        greedy, greedy_ms = None, 0
        if show_greedy:
            start = time.time()
            greedy, _ = caption_image(model, vocab, image, transform, device, int(max_len))
            greedy_ms = (time.time() - start) * 1000

        words = [vocab.itos[t] for t in beams[0]["tokens"]]
        return (viewer_html(image, words, beams[0]["alphas"], use_attention),
                gr.update(value=details_html(beams, int(beam_size), beam_ms, greedy, greedy_ms), visible=True))

    with gr.Blocks(title="Image Caption Generator") as app:
        gr.HTML(f"""<h1>Image Caption Generator</h1>
<p>{escape(cfg.encoder_name.replace("resnet", "ResNet-"))} encoder and LSTM decoder{" with Bahdanau attention" if use_attention else ""},
trained on MS-COCO.</p>""", elem_id="intro")

        with gr.Row(equal_height=False):
            with gr.Column(scale=4, min_width=300):
                image = gr.Image(type="pil", label="Photo", height=260, buttons=[])
                btn = gr.Button("Generate caption", variant="primary", size="lg")
                photos = example_photos()
                if photos:
                    gr.Examples(examples=photos, inputs=image, label="Examples from the test set", elem_id="examples")
                with gr.Accordion("Decoding settings", open=False):
                    beam_size = gr.Slider(1, 10, value=5, step=1, label="Beam width",
                                          info="1 is the same as greedy")
                    length_penalty = gr.Slider(0.0, 1.5, value=0.7, step=0.1, label="Length penalty",
                                               info="Higher gives longer captions")
                    no_repeat = gr.Radio(["off", "2", "3", "4"], value="3", label="Block repeated phrases",
                                         info="Length in words of a phrase that may not appear twice")
                    max_len = gr.Slider(5, cfg.max_caption_len, value=min(30, cfg.max_caption_len),
                                        step=1, label="Maximum length")
                    show_greedy = gr.Checkbox(value=True, label="Also show the greedy caption")

            with gr.Column(scale=8, min_width=320):
                result = gr.HTML(EMPTY, elem_id="result")
                details = gr.HTML(visible=False, elem_id="details")

        inputs = [image, beam_size, length_penalty, no_repeat, max_len, show_greedy]
        btn.click(generate, inputs, [result, details])
        image.change(generate, inputs, [result, details], show_progress="minimal")

    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=str(ROOT / "checkpoints" / "attention" / "best.pt"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--share", action="store_true")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    device = get_device(args.device)
    model, vocab, cfg = load_for_inference(args.checkpoint, device)
    print("loaded", args.checkpoint, "on", device)
    make_app(model, vocab, cfg, device).launch(share=args.share, server_port=args.port, theme=THEME, css=CSS,
                                               footer_links=[])
