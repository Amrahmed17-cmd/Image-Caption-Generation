from dataclasses import dataclass


@dataclass
class Config:
    data_dir: str = "."
    images_subdir: str = "img/Images"
    processed_dir: str = "processed_text"
    captions_file: str = "captions.txt"
    checkpoint_dir: str = "checkpoints"

    image_size: int = 224
    batch_size: int = 32
    num_workers: int = 2
    min_word_freq: int = 5
    max_caption_len: int = 40
    seed: int = 42

    encoder_name: str = "resnet50"
    pretrained: bool = True
    fine_tune_encoder: bool = False
    embed_dim: int = 256
    decoder_dim: int = 512
    dropout: float = 0.5
    attention: str = "none"
    attention_dim: int = 256

    epochs: int = 15
    lr: float = 4e-4
    encoder_lr: float = 1e-5
    grad_clip: float = 5.0
    alpha_c: float = 1.0
    device: str = "auto"
