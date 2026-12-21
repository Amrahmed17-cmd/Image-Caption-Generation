# Image Caption Generation

Give the model a photo and it writes a sentence describing it. This project trains two encoder-decoder captioning models on MS-COCO, one with Bahdanau attention and one without, and compares them under identical conditions. It includes the full pipeline: data download, text preprocessing, training, beam search, evaluation, visualization and a web app.

![The web app, showing where the model looked when it wrote the word "racquet"](assets/gui.jpg)

*Click any word in the caption and the photo lights up where the model was looking when it wrote it.*

## Contents

- [Results](#results)
- [How it works](#how-it-works)
- [Setup](#setup)
- [Get the data](#get-the-data)
- [Train](#train)
- [Caption your own photos](#caption-your-own-photos)
- [Evaluate](#evaluate)
- [Visualize](#visualize)
- [Tests](#tests)
- [Project structure](#project-structure)
- [Configuration](#configuration)
- [Limitations](#limitations)

## Results

Both models were scored on the same 2,000 test images, which were never used in training. Each image has 5 reference captions. Scores use greedy decoding.

| Metric | Baseline | Attention | Difference |
|---|---:|---:|---:|
| BLEU-1 | 0.7019 | **0.7039** | +0.0020 |
| BLEU-2 | 0.5244 | **0.5271** | +0.0027 |
| BLEU-3 | 0.3755 | **0.3790** | +0.0034 |
| BLEU-4 | 0.2659 | **0.2697** | +0.0038 |
| METEOR | 0.2323 | **0.2345** | +0.0023 |
| CIDEr | 0.8623 | **0.8809** | +0.0186 |

**What this shows.** The attention model scores higher on every metric, but the gap is small. A paired bootstrap of the per-image scores (10,000 resamples) gives 95% confidence intervals that include zero for all six metrics. For CIDEr, the interval is −0.0039 to +0.0422. On this test set, the improvement is therefore not statistically significant.

Attention also reduces repetition: 334 of its captions contain a repeated phrase, compared with 384 for the baseline. It also makes the model easier to interpret, because every word comes with a map of where the model looked.

### Training

| Model | Epochs | Best epoch | Best validation loss | Final training loss |
|---|---:|---:|---:|---:|
| Baseline | 15 | 6 | 2.5539 | 1.6660 |
| Attention | 15 | 7 | **2.5406** | 1.5242 |

![Validation loss of both models over 15 epochs](report_figures/comparison.png)

Both models start to overfit after epoch 6 or 7, so the checkpoint with the lowest validation loss (`best.pt`) is the one used everywhere.

### Attention maps

![Attention heatmap for each word of the caption "a baseball player is swinging at a pitch"](report_figures/attention_3.png)

For "player", the attention centers right next to the batter. For linking words such as "is" and "at", it spreads out, because those words don't correspond to anything in the photo.

## How it works

```mermaid
flowchart TD
    A["Photo<br/>224 x 224"] --> B["ResNet-50<br/>pretrained, frozen"]
    B --> C["49 image regions<br/>2048 features each"]
    C --> D{"Attention"}
    D -->|"baseline: plain average"| E["Context vector"]
    D -->|"Bahdanau: learned weights"| E
    E --> F["LSTM decoder"]
    G["Previous word"] --> F
    F --> H["Next word"]
    H -.-> G
    F -.->|"hidden state"| D
```

1. **Encoder.** A ResNet-50 pretrained on ImageNet, without its classifier, turns the photo into a 7 × 7 grid of 49 regions with 2,048 features each. Its weights stay frozen.
2. **Attention.** At every step, the decoder needs one summary of the image. The baseline averages all 49 regions. The attention model computes a new weighted average for each word.
3. **Decoder.** An LSTM receives the previous word and the image summary, then predicts the next word until it produces `<end>`.

Bahdanau attention scores each region $f_i$ against the previous LSTM hidden state $h_{t-1}$:

$$e_{t,i} = v^\top \tanh(W_f f_i + W_h h_{t-1}) \qquad \alpha_{t} = \mathrm{softmax}(e_{t}) \qquad c_t = \sum_{i=1}^{49} \alpha_{t,i} f_i$$

Training minimizes cross-entropy. The attention model adds a term that encourages it to cover the whole image over the course of a caption:

$$L = L_{CE} + \lambda \cdot \mathrm{mean}\left[\left(1 - \sum_t \alpha_{t,i}\right)^2\right], \quad \lambda = 1$$

The two models share the same encoder, vocabulary, data split and training settings, so attention, with its coverage term, is the only difference between them.

**Decoding.** Greedy search picks the most likely word at each step. Beam search keeps the best *k* partial captions, normalizes their scores by length, never outputs `<unk>`, and can block repeated phrases.

## Setup

You need Python 3.10 or newer (tested on 3.12). An NVIDIA GPU is strongly recommended for training.

```bash
git clone -b new-image-captioner https://github.com/Amrahmed17-cmd/Image-Caption-Generation.git
cd Image-Caption-Generation
pip install -r requirements.txt
```

On Windows, `pip` may install the CPU-only version of PyTorch. For GPU support, use the install command from [pytorch.org](https://pytorch.org/get-started/locally/) first.

Evaluation also needs **Java**, which METEOR and the caption tokenizer run on (tested with Java 17). Check it with `java -version`.

## Get the data

The data is not stored on this branch. Three commands, run from the project root, download and prepare it:

```bash
python preprocessing/download_coco.py
python preprocessing/prepare_text_data.py --captions data/captions.txt --output data/processed_text
python preprocessing/verify_prepared_data.py
```

The first command downloads about 3 GB of images plus a 241 MB annotations file. If it is interrupted, run it again and it continues where it stopped.

The subset is chosen with a fixed seed (42), so everyone gets the same images and the same split:

| Split | Images | Captions |
|---|---:|---:|
| Train | 16,000 | 80,000 |
| Validation | 2,000 | 10,000 |
| Test | 2,000 | 10,000 |

The vocabulary has 4,272 entries: words that appear at least 5 times in the training captions, plus 4 special tokens. Captions average 10.5 words.

## Train

Trained checkpoints are not stored on this branch either, so train the models before using the other scripts:

```bash
python training/train.py --checkpoint_dir checkpoints/baseline
python training/train_attention.py
```

An epoch takes about 5 minutes on an RTX 4060 Laptop GPU. Each run saves three files in its checkpoint folder:

| File | Contents |
|---|---|
| `best.pt` | Model with the lowest validation loss |
| `last.pt` | Model after the latest epoch, used to resume |
| `history.json` | Losses and learning rate for every epoch |

Checkpoints include the settings and vocabulary, so captioning a photo needs only the `.pt` file. To continue an interrupted run:

```bash
python training/train_attention.py --resume checkpoints/attention/last.pt
```

## Caption your own photos

### Web app

```bash
python GUI/app.py
```

Open http://127.0.0.1:7860, then upload a photo or pick an example. Useful options:

| Option | What it does |
|---|---|
| `--checkpoint checkpoints/baseline/best.pt` | Uses the baseline model, which has no attention maps |
| `--share` | Creates a temporary public link |
| `--port 7861` | Uses another port |

### Command line

Caption one photo with the attention model and display it. Without a path, a file picker opens:

```bash
python predict_image.py photo.jpg
```

Caption several photos or a whole folder, with full control over beam search:

```bash
python inference/beam_search.py --checkpoint checkpoints/attention/best.pt --image photo.jpg my_folder --beam_size 5 --no_repeat_ngram 3 --top_n 3 --compare
```

| Option | Default | Meaning |
|---|---:|---|
| `--beam_size` | 3 | Captions kept at each step |
| `--length_penalty` | 0.7 | Higher values favor longer captions |
| `--no_repeat_ngram` | 0 | Blocks repeated phrases of this many words (0 is off) |
| `--top_n` | 1 | Number of captions to print |
| `--compare` | off | Also prints the greedy caption |

### From Python

```python
from datasets.dataset import get_transforms
from inference.beam_search import caption_image_beam
from utils import get_device, load_for_inference

device = get_device()
model, vocab, cfg = load_for_inference("checkpoints/attention/best.pt", device)
transform = get_transforms(cfg.image_size)["eval"]

caption, beams = caption_image_beam(model, vocab, "photo.jpg", transform, device, beam_size=5)
print(caption)
```

## Evaluate

```bash
python evaluation/evaluate.py
```

This captions the test set with both models and writes the following to `evaluation/results/`:

| File | Contents |
|---|---|
| `comparison.json` | Scores of both models side by side |
| `<model>/metrics.json` | Overall and per-image scores |
| `<model>/predictions.csv` | Every generated caption with its references |
| `<model>/error_analysis.csv` | Captions flagged as repeated, very short or far from the references |

The results reported above are already included in that folder.

## Visualize

```bash
python visualization/eda_captions.py
python visualization/loss_plots.py
python visualization/attention_maps.py --num-images 3
python visualization/metric_stats.py
```

| Script | Output in `report_figures/` |
|---|---|
| `eda_captions.py` | Caption lengths, most common words, sample photos, split sizes |
| `loss_plots.py` | Loss curves and the experiment table |
| `attention_maps.py` | One heatmap per word for test photos |
| `metric_stats.py` | Mean, spread and quartiles of each metric |

## Tests

```bash
python -m unittest
python tests/test_smoke.py
```

The tests need neither the dataset nor trained checkpoints. They cover text preprocessing, data loading, the attention module, both models and beam search.

## Project structure

```text
├── config.py                       All settings in one place
├── utils.py                        Seeds, device selection, checkpoints
├── predict_image.py                Caption one photo and display it
├── preprocessing/
│   ├── download_coco.py            Downloads the COCO subset
│   ├── prepare_text_data.py        Cleans, splits and encodes the captions
│   ├── verify_prepared_data.py     Checks the prepared data
│   └── vocab.py                    Tokenizer and vocabulary
├── datasets/
│   ├── dataset.py                  Dataset, transforms and loaders
│   └── check_real_data.py          Loads one batch of each split as a check
├── models/
│   ├── model.py                    Encoder, LSTM decoder, baseline
│   ├── attention.py                Bahdanau attention
│   └── attention_decoder.py        Decoder and model with attention
├── training/
│   ├── train.py                    Trains the baseline
│   └── train_attention.py          Trains the attention model
├── inference/
│   ├── inference.py                Greedy captioning
│   └── beam_search.py              Beam search captioning
├── evaluation/
│   ├── evaluate.py                 Scores and compares both models
│   ├── metrics.py                  BLEU, METEOR and CIDEr
│   ├── error_analysis.py           Flags weak captions
│   └── results/                    Saved scores and captions
├── visualization/                  Scripts for the figures and statistics
├── report_figures/                 Generated figures and tables
├── GUI/app.py                      Web app
└── tests/                          Unit tests and smoke test
```

`data/` and `checkpoints/` are created by the steps above and are ignored by git.

## Configuration

Defaults are in `config.py`. Both training scripts accept the settings as command-line options, for example `--epochs 20 --batch_size 64`.

| Setting | Value | Setting | Value |
|---|---|---|---|
| Image size | 224 × 224 | Optimizer | Adam |
| Encoder | ResNet-50, frozen | Learning rate | 4e-4, halved when validation loss stalls |
| Word embedding | 256 | Batch size | 32 |
| LSTM hidden size | 512 | Epochs | 15 |
| Attention size | 256 | Gradient clipping | 5.0 |
| Dropout | 0.5 | Seed | 42 |

The baseline decoder has 11.2 million trainable parameters and the attention decoder has 11.8 million.

## Limitations

- **Small training set.** The models train on 16,000 images, a fraction of the 123,287 available in COCO 2017, so they can miss or confuse less common objects.
- **Frozen encoder.** The image features come from ImageNet and are not tuned for captioning. `--fine_tune_encoder` enables tuning, but it has not been evaluated here.
- **Coarse attention.** The maps have only 7 × 7 cells, so small objects cannot be located precisely.
- **One training run each.** Each model was trained with a single seed, so the results do not include variation between runs.

## References

- Vinyals et al., [Show and Tell: A Neural Image Caption Generator](https://arxiv.org/abs/1411.4555), 2015
- Xu et al., [Show, Attend and Tell: Neural Image Caption Generation with Visual Attention](https://arxiv.org/abs/1502.03044), 2015
- Bahdanau et al., [Neural Machine Translation by Jointly Learning to Align and Translate](https://arxiv.org/abs/1409.0473), 2015
- Lin et al., [Microsoft COCO: Common Objects in Context](https://arxiv.org/abs/1405.0312), 2014

Photos shown here come from the MS-COCO dataset and are subject to the [COCO terms of use](https://cocodataset.org/#termsofuse).
