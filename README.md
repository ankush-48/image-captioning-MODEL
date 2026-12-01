# Image Caption Generator

**Turn an uploaded image into a natural-language description with a CNN–LSTM inference pipeline and a Flask web interface.**

Built by [Ankush Yadav](https://github.com/ankush-48), this project connects computer vision and sequence generation in one upload-and-caption experience. DenseNet201 extracts visual features, a trained LSTM decoder predicts words, and Flask returns the caption alongside the uploaded image.

[Explore the application code](APP.PY) · [View the interface](templates/index.html) · [Browse sample inputs](static/uploads)

## Sample image gallery

These seven images are **sample inputs already committed to the repository**. They are not interface screenshots or verified image–caption result pairs. Click an image to open the original.

<p>
<a href="static/uploads/1000268201_693b08cb0e.jpg"><img src="static/uploads/1000268201_693b08cb0e.jpg" alt="Repository sample input 1" width="260" /></a>
<a href="static/uploads/10815824_2997e03d76.jpg"><img src="static/uploads/10815824_2997e03d76.jpg" alt="Repository sample input 2" width="260" /></a>
<a href="static/uploads/27782020_4dab210360.jpg"><img src="static/uploads/27782020_4dab210360.jpg" alt="Repository sample input 3" width="260" /></a>
<a href="static/uploads/42637986_135a9786a6.jpg"><img src="static/uploads/42637986_135a9786a6.jpg" alt="Repository sample input 4" width="260" /></a>
<a href="static/uploads/51rayl0HnRL._UF8941000_QL80_.jpg"><img src="static/uploads/51rayl0HnRL._UF8941000_QL80_.jpg" alt="Repository sample input 5" width="260" /></a>
<a href="static/uploads/download.jpg"><img src="static/uploads/download.jpg" alt="Repository sample input 6" width="260" /></a>
<a href="static/uploads/download_1.jpg"><img src="static/uploads/download_1.jpg" alt="Repository sample input 7" width="260" /></a>
</p>

To try an example locally, download one of these images and select it in the running application's upload form.

## What the application does

- Accepts an image through a browser upload form.
- Saves the upload using a sanitized filename.
- Extracts visual features using DenseNet201.
- Generates a caption word by word with a trained model and tokenizer.
- Displays the returned caption with an image preview.
- Shows a processing indicator while the form submits.

This repository contains an **inference application**, rather than a model-training workflow. Potential uses include exploring image descriptions, visual search concepts and accessibility-related interfaces; this demo does not establish suitability for those uses.

## How it works

```mermaid
flowchart LR
    A["Browser image upload"] --> B["Flask: save image"]
    B --> C["Resize to 224 × 224"]
    C --> D["Scale pixels to 0–1"]
    D --> E["DenseNet201 feature extractor"]
    E --> F["LSTM decoder + tokenizer"]
    F --> G["Caption and image preview"]
```

The feature extractor uses DenseNet201's penultimate layer. Decoding starts with `startseq`, pads the current token sequence to 34 positions and selects the highest-scoring predicted token at each step. Generation stops at `endseq`, an unmapped token or the configured iteration limit.

The current implementation scales pixels by `255.0`. Any replacement model must use compatible feature extraction, preprocessing, vocabulary and sequence-length settings.

## Technology

| Layer | Implementation |
| --- | --- |
| Web server | Flask 2.3.3 |
| Inference | TensorFlow 2.15.0 / Keras 2.15.0 |
| Visual features | DenseNet201 |
| Caption decoding | LSTM model with greedy token selection |
| Image handling | Pillow 10.3.0 |
| Numerical operations | NumPy 1.26.4 |
| Interface | HTML, CSS, JavaScript and Jinja templates |

The full dependency list is in [requirements.txt](requirements.txt).

## Run locally

Use a Python environment compatible with the pinned TensorFlow dependencies, such as Python 3.10.

### 1. Clone the repository

```bash
git clone https://github.com/ankush-48/image-captioning-MODEL.git
cd image-captioning-MODEL
python -m venv .venv
```

Activate the environment:

**Windows PowerShell**

```powershell
.\.venv\Scripts\Activate.ps1
```

**macOS / Linux**

```bash
source .venv/bin/activate
```

### 2. Install dependencies

```bash
python -m pip install -r requirements.txt
```

### 3. Check the inference assets

The application expects these files in the working directory:

- `cnn_lstm_final.h5` — trained caption-generation model.
- `cnn_tokenizer.pkl` — matching tokenizer.

Both paths appear in the repository. Confirm that your checkout contains the actual usable artifacts, and that the model and tokenizer are compatible. Load pickle files only from a trusted source. DenseNet201 may download its pretrained weights on first startup.

### 4. Start the application

From the repository root:

```bash
python APP.PY
```

Open [http://127.0.0.1:5000](http://127.0.0.1:5000), choose an image and select **Generate Caption**.

The entry point is named **`APP.PY`**; use that casing on case-sensitive systems.

## Repository structure

```text
image-captioning-MODEL/
├── APP.PY                  # Flask routes and inference pipeline
├── cnn_lstm_final.h5        # Captioning-model artifact
├── cnn_tokenizer.pkl        # Tokenizer artifact
├── requirements.txt        # Pinned Python dependencies
├── templates/
│   └── index.html          # Upload form and result presentation
├── static/
│   └── uploads/            # Committed samples and saved uploads
└── README.md
```

## Troubleshooting

| Symptom | What to check |
| --- | --- |
| “Model not loaded” | Inspect the startup log; check the model, tokenizer and working directory. |
| Error loading an H5 model | Check artifact integrity and compatibility with the pinned TensorFlow/Keras versions. |
| Error processing an image | Try a valid JPEG or PNG and inspect the feature-extraction log. |
| Upload cannot be saved | Ensure `static/uploads` exists and is writable. |
| First launch takes longer | DenseNet201 may need to download pretrained weights. |
| Caption is generic or inaccurate | Model quality, vocabulary and preprocessing affect results; the application also has a generic empty-output fallback. |

## Current scope and limitations

- Caption accuracy, BLEU/METEOR scores and inference latency are not established by this README.
- The sample gallery does not prove that particular captions were generated for those images.
- Generation runs synchronously within the upload request; there is no background inference queue.
- The application saves uploads locally without automatic cleanup.
- The server starts in Flask debug mode for local development. Public deployment would require production configuration, server-side upload validation, size limits and storage controls.
- Some decorative image references in the HTML template do not have matching committed assets.

## Next improvements

- Capture reproducible image–caption pairs and application screenshots.
- Add an evaluation workflow with a documented dataset and caption-quality metrics.
- Add upload validation, request limits and temporary-file cleanup.
- Test preprocessing compatibility and model-loading failures.
- Prepare a production serving configuration and measure inference latency.

## Author

**Ankush Yadav** · [GitHub](https://github.com/ankush-48)

For the implementation details, start with [APP.PY](APP.PY).
