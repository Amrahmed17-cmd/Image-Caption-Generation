# app.py
# Gradio demo for the caption model - upload an image, get a caption.
# Shows beam search and greedy side by side so we can compare them.


import argparse
import os
import time

import gradio as gr
import numpy as np
from PIL import Image

from inference.beam_search import IMAGE_EXTS, caption_image_beam
from dataset import get_transforms
from inference import caption_image
from utils import get_device, load_for_inference


def attention_maps(image, tokens, alphas, vocab, max_words=20):
    # one red heatmap per word, alphas is [L, 49] (7x7 grid)
    if alphas.numel() == 0:
        return []
    size = int(alphas.size(1) ** 0.5)
    img = image.convert("RGB").resize((224, 224))
    words = [vocab.itos[t] for t in tokens] + ["<end>"]
    results = []
    for word, a in list(zip(words, alphas))[:max_words]:
        a = a.reshape(size, size).numpy()
        a = (a - a.min()) / (a.max() - a.min() + 1e-8)
        mask = Image.fromarray((a * 255).astype(np.uint8)).resize(img.size, Image.BILINEAR)
        red = Image.new("RGB", img.size, (255, 40, 40))
        out = Image.composite(red, img, mask.point(lambda v: int(v * 0.6)))
        results.append((out, word))
    return results


def make_app(model, vocab, cfg, device):
    transform = get_transforms(cfg.image_size)["eval"]
    use_attention = cfg.attention != "none"

    def generate(image, beam_size, length_penalty, no_repeat, max_len, show_greedy):
        if image is None:
            raise gr.Error("Please upload an image first")
        no_repeat = 0 if no_repeat == "off" else int(no_repeat)

        start = time.time()
        caption, beams = caption_image_beam(model, vocab, image, transform, device, int(beam_size),
                                            int(max_len), float(length_penalty), no_repeat)
        beam_time = time.time() - start

        greedy = ""
        info = f"Beam search (k={int(beam_size)}): {beam_time * 1000:.0f} ms"
        if show_greedy:
            start = time.time()
            greedy, _ = caption_image(model, vocab, image, transform, device, int(max_len))
            info += f" | Greedy: {(time.time() - start) * 1000:.0f} ms"

        rows = []
        for i, b in enumerate(beams):
            rows.append([i + 1, b["caption"], round(b["score"], 3), round(b["logprob"], 3)])

        maps = []
        if use_attention:
            maps = attention_maps(image, beams[0]["tokens"], beams[0]["alphas"], vocab)
        return caption, greedy, rows, info, maps

    with gr.Blocks(title="Image Caption Generator") as app:
        gr.Markdown("# Image Caption Generator")
        gr.Markdown(f"{cfg.encoder_name} encoder + LSTM decoder"
                    f"{' + attention' if use_attention else ''}, trained on Flickr8k. "
                    "Upload a picture to compare beam search with greedy decoding.")

        with gr.Row():
            with gr.Column():
                image = gr.Image(type="pil", label="Image", height=320)
                with gr.Accordion("Settings", open=True):
                    beam_size = gr.Slider(1, 10, value=5, step=1, label="Beam width",
                                          info="1 is the same as greedy")
                    length_penalty = gr.Slider(0.0, 1.5, value=0.7, step=0.1, label="Length penalty",
                                               info="higher = longer captions")
                    no_repeat = gr.Radio(["off", "2", "3", "4"], value="3", label="Block repeated phrases",
                                         info="stops stuff like 'a red shirt and a red shirt'")
                    max_len = gr.Slider(5, cfg.max_caption_len, value=min(30, cfg.max_caption_len),
                                        step=1, label="Max length")
                    show_greedy = gr.Checkbox(value=True, label="Show greedy caption too")
                btn = gr.Button("Generate", variant="primary")

            with gr.Column():
                beam_out = gr.Textbox(label="Beam search", lines=2)
                greedy_out = gr.Textbox(label="Greedy", lines=2)
                info = gr.Markdown()
                table = gr.Dataframe(headers=["#", "Caption", "Score", "Log prob"],
                                     label="Top captions", interactive=False, wrap=True)
                gallery = gr.Gallery(label="Attention", columns=5, height="auto",
                                     visible=use_attention)

        inputs = [image, beam_size, length_penalty, no_repeat, max_len, show_greedy]
        outputs = [beam_out, greedy_out, table, info, gallery]
        btn.click(generate, inputs, outputs)
        image.upload(generate, inputs, outputs)

        if os.path.isdir("examples"):
            examples = [os.path.join("examples", f) for f in sorted(os.listdir("examples"))
                        if f.lower().endswith(IMAGE_EXTS)]
            if examples:
                gr.Examples(examples=examples, inputs=image)

    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="checkpoints/best.pt")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--share", action="store_true")
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()

    device = get_device(args.device)
    model, vocab, cfg = load_for_inference(args.checkpoint, device)
    print("loaded", args.checkpoint, "on", device)
    make_app(model, vocab, cfg, device).launch(share=args.share, server_port=args.port)