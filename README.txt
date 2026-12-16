PERSON 1 - FLICKR8K TEXT PREPROCESSING

This package contains the processed caption data and the code used to create it.

DATA SOURCE
- captions.txt from the supplied Flickr8k archive
- 40,455 caption rows
- 8,091 unique images
- 5 captions per image
- The image files themselves were not included in the supplied captions archive.

PROCESSED_TEXT
- splits/train.csv, val.csv, test.csv: cleaned captions with columns image,caption
- encoded/train.jsonl, val.jsonl, test.jsonl: cleaned caption, tokens, and token_ids
- vocab.json: vocabulary in the project's existing itos format
- split_manifest.json: exact image names in each split
- summary.json: dataset and split statistics

PREPROCESSING
- Captions are lowercased, punctuation is removed, and whitespace is normalized. Apostrophes are retained.
- Tokenization uses the same regular expression as vocab.py.
- Images are split by image name using seed 42 and ratios 80/10/10. Captions from one image stay in one split.
- Vocabulary is built from TRAIN captions only, with min_freq=5.
- Token IDs: <pad>=0, <start>=1, <end>=2, <unk>=3.
- Each encoded caption includes <start> and <end>. Batch padding remains the responsibility of teammate 2 in dataset.py.

REPRODUCE
python prepare_text_data.py --captions path/to/captions.txt --output processed_text

INTEGRATION
The existing dataset.py can keep reading a CSV with columns image,caption. To use these prepared splits, teammate 2 should read each split CSV instead of splitting the original captions again, and should load vocab.json with Vocabulary.from_dict(json.load(file)). Do not change transforms, Dataset, DataLoader, or batch padding as part of Person 1 work. Coordinate this integration with teammate 2 before replacing the current get_loaders flow.
