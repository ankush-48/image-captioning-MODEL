# Image Caption Generator

Upload a photo and get a one-sentence description. DenseNet201 extracts image features, an LSTM decoder writes the caption with beam search, and Flask serves the page.

**[Try it in your browser](https://ankush-48.github.io/image-captioning-MODEL/)**. The model is converted to ONNX and runs on your device, so photos are not uploaded. The first caption downloads about 46 MB.

## Sample output

Captions produced by the committed model. They show its weaknesses well.

| Image | Model caption | What the image shows |
| --- | --- | --- |
| <img src="samples/1000268201_693b08cb0e.jpg" alt="one small child climbing steps to a wooden hut" width="180"> | two children are sitting on the sidewalk | Wrong: one small child climbing steps to a wooden hut |
| <img src="samples/10815824_2997e03d76.jpg" alt="a girl leading a horse beside a fire" width="180"> | group of people are playing in the grass | Mostly wrong: a girl leading a horse beside a fire |
| <img src="samples/27782020_4dab210360.jpg" alt="people walking past a painted puppet-theatre cart" width="180"> | man in black jacket is sitting on the street | Wrong: people walking past a painted puppet-theatre cart |
| <img src="samples/42637986_135a9786a6.jpg" alt="two people sitting on a pier" width="180"> | man is sitting on the beach | Partly right: two people sitting on a pier |

## Run it

Needs Python 3.10 or 3.11.

```bash
git clone https://github.com/ankush-48/image-captioning-MODEL.git
cd image-captioning-MODEL
python -m venv .venv
source .venv/bin/activate      # Windows: .\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
python app.py                  # http://127.0.0.1:5000
```

DenseNet201 weights download on the first start. With Docker:

```bash
docker build -t captioner .
docker run -p 127.0.0.1:5000:5000 captioner
```

## How it works

```mermaid
flowchart LR
    A[Upload] --> B[Validate in memory] --> C[DenseNet201] --> D[LSTM + beam search] --> E[Caption]
```

| Setting | Committed model |
| --- | --- |
| Vocabulary | 8,485 entries |
| Caption length | 34 tokens |
| Image input | 224 x 224, pixels / 255 |
| Image features | One pooled 1920-value vector |
| Decoding | Beam search, width 3 |

## Security

- Only real JPEG and PNG files are accepted, up to 5 MB and 25 megapixels.
- Uploads stay in memory and are never written to disk.
- The tokenizer pickle is read with an allow-list, so it cannot run arbitrary code.
- Debug mode is off, and responses carry a content security policy.
- Each client address is limited to 20 captions a minute, counted per server process.
- There is no authentication. Behind a reverse proxy, configure trusted proxy headers, or all visitors share one limit.

## Train and evaluate

The scripts use Flickr8k's official train, dev and test splits and build the vocabulary from training captions only. The new decoder attends over 49 image regions and masks padding. Get the Flickr8k images and text files (research use), then:

```bash
pip install -r requirements-train.txt
python -m training.train --images data/Flicker8k_Dataset --text data/Flickr8k_text
python -m training.evaluate --images data/Flicker8k_Dataset --text data/Flickr8k_text --model-dir artifacts
MODEL_DIR=artifacts python app.py
```

On native Windows, TensorFlow 2.15 does not use the GPU. Use WSL2 or a Linux machine.

## Results and limitations

Measured on the 1,000 images of Flickr8k's official test split, beam width 3:

| BLEU-1 | BLEU-2 | BLEU-3 | BLEU-4 | METEOR |
| --- | --- | --- | --- | --- |
| 0.529 | 0.340 | 0.214 | 0.129 | 0.301 |

[The evaluation workflow](.github/workflows/evaluate.yml) reproduces these on GitHub Actions.

- **Accuracy is modest.** Captions often get the count, action or setting wrong.
- The scores are likely slightly optimistic: the model's vocabulary appears to come from all 40,455 Flickr8k captions, including test captions.
- The committed model's original training code is not in this repository.
- The training scripts above (attention decoder, training-only vocabulary) have not been run yet and did not produce these results.

## Tests

```bash
pip install -r requirements-test.txt
python -m pytest
```

## Layout

```text
app.py          web routes and security headers
captioner/      model loading, decoding, upload validation, vocabulary
training/       data preparation, training, evaluation
tests/          unit and web tests
```
