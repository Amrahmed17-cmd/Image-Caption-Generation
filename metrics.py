from pycocoevalcap.bleu.bleu import Bleu
from pycocoevalcap.cider.cider import Cider
from pycocoevalcap.meteor.meteor import Meteor
from pycocoevalcap.tokenizer.ptbtokenizer import PTBTokenizer


def prepare_data(references, predictions):
    gts = {}
    res = {}

    for image_id in sorted(references):
        gts[image_id] = [{"caption": caption} for caption in references[image_id]]
        res[image_id] = [{"caption": predictions[image_id]}]

    return gts, res


def compute_metrics(references, predictions):
    gts, res = prepare_data(references, predictions)

    tokenizer = PTBTokenizer()
    gts = tokenizer.tokenize(gts)
    res = tokenizer.tokenize(res)

    bleu_scores, bleu_images = Bleu(4).compute_score(gts, res)

    meteor_score, meteor_images = Meteor().compute_score(gts, res)

    cider_score, cider_images = Cider().compute_score(gts, res)

    corpus = {
        "BLEU-1": float(bleu_scores[0]),
        "BLEU-2": float(bleu_scores[1]),
        "BLEU-3": float(bleu_scores[2]),
        "BLEU-4": float(bleu_scores[3]),
        "METEOR": float(meteor_score),
        "CIDEr": float(cider_score),
    }

    image_ids = sorted(references)
    per_image = {}

    for i, image_id in enumerate(image_ids):
        per_image[image_id] = {
            "BLEU-1": float(bleu_images[0][i]),
            "BLEU-2": float(bleu_images[1][i]),
            "BLEU-3": float(bleu_images[2][i]),
            "BLEU-4": float(bleu_images[3][i]),
            "METEOR": float(meteor_images[i]),
            "CIDEr": float(cider_images[i]),
        }

    return {
        "num_images": len(image_ids),
        "corpus": corpus,
        "per_image": per_image,
    }
