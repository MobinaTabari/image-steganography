# SteganoLab — Image Steganography and ML Steganalysis

An undergraduate research project for **hiding UTF-8 text inside images**, detecting statistical signs of LSB embedding with a **Support Vector Machine (SVM)**, and recovering supported hidden messages with **CRC32 integrity verification**.

SteganoLab offers a local Streamlit interface with two workflows: **Hide Message** and **Detect & Extract**. It implements two spatial-domain, 1-bit LSB embedding methods:

- **Sequential LSB:** writes payload bits to consecutive RGB-channel positions after a fixed header.
- **PRNG-based LSB:** uses a seed to select distinct RGB-channel positions after the header.

> **Research scope:** This is a demonstration of a specified V2 LSB format and an experimentally evaluated statistical classifier. It is not an encryption tool, and its ML predictions are not proof that an arbitrary image contains a secret message.

## Features

- Embed and recover UTF-8 text, including non-English characters.
- Choose sequential or seeded PRNG-based 1-bit LSB embedding.
- Download stego images as **lossless PNG** files.
- Inspect image content with a pre-trained **SVM** steganalysis model where the input meets the supported image conditions.
- Independently attempt V2 message extraction, with method and payload integrity checks.
- View independent-evaluation results and limitations inside the dashboard.
- Run automated extraction, embedding-integration, and edge-case tests.

## Quick start (Windows / PowerShell)

The application's dependencies and trained model must be included in the local checkout. The research image dataset is **not required** just to run the Streamlit application.

### 1. Get the project

```powershell
git clone https://github.com/MobinaTabari/image-steganography.git
cd image-steganography
git switch integration/v2
```

The integration branch is shown here because this version has been developed there. If the project has subsequently been merged into `main`, switch to the intended release branch instead.

### 2. Create an isolated Python environment

Python **3.12** was used during development.

```powershell
py -3.12 -m venv .venv
```

The following commands call the environment's Python directly, so PowerShell activation is not required:

```powershell
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

### 3. Launch the application

```powershell
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Open the local URL printed by Streamlit, typically <http://localhost:8501>. Another port, such as `8502`, is normal if the default port is already occupied. Stop the application using **Ctrl+C** in its terminal.

**Model requirement:** Check that `models/svm_steganalysis_v1.joblib` and the corresponding metadata file are present if you want to use SVM detection. A missing model will prevent the trained-model functionality from working even if the interface opens.

## Using the application

### Hide Message

1. Open the **Hide Message** tab.
2. Upload a cover image (PNG or JPG as supported by the current interface).
3. Type a UTF-8 secret message.
4. Select **Sequential LSB** or **PRNG-based LSB**. For PRNG, record the seed you choose.
5. Click **Embed Message** and download the resulting PNG.

**Keep the resulting image as PNG.** Lossy re-encoding to JPEG, resizing, filtering, or editing pixels may destroy embedded bits.

### Detect & Extract

1. Open the **Detect & Extract** tab.
2. Upload a stego PNG or another PNG to inspect.
3. Enter the matching PRNG seed if the embedded message uses PRNG; leave it empty for sequential extraction or if the seed is unknown.
4. Click **Detect & Extract**.
5. Read the two separate results:
   - **Statistical ML detection:** SVM prediction and signed decision score, when the image is supported.
   - **Verified V2 extraction:** whether a compatible V2 header and CRC32-verified message were found.

An SVM decision score **is not a probability or percentage of confidence**. A positive score points toward *Stego* and a negative score toward *Cover* under the deployed model's decision rule. An unsuccessful extraction does not automatically prove an image is a cover; for example, a PRNG image with the wrong seed can fail CRC32 verification.

**Image support:** The currently deployed ML model was evaluated on **256 × 256 RGB PNG** images under this project's experimental setup. V2 extraction is a separate process and can work on other image sizes if the embedded data has been preserved and the V2 format is supported.

## V2 payload format

Both embedding methods share a **14-byte (112-bit) header**, stored sequentially in the LSBs of the first 112 flattened RGB-channel values.

| Header field | Size | Description |
| --- | ---: | --- |
| Magic identifier | 4 bytes | `STEG` |
| Version | 1 byte | `2` |
| Method | 1 byte | `0` = Sequential; `1` = PRNG |
| Payload length | 4 bytes | UTF-8 payload byte count, big-endian |
| CRC32 | 4 bytes | Payload checksum, big-endian |

Payload bits are encoded most-significant-bit first and placed after the header:

- **Sequential:** RGB-channel offsets starting at index `112`.
- **PRNG:** distinct positions obtained with `random.Random(seed).sample(...)` from the channel offsets following the header.

Successful extraction requires a supported header and a matching payload checksum. For PRNG, the correct seed is also required.

**Security limitation:** CRC32 is an error-detection checksum, **not** encryption, a digital signature, or cryptographic authentication. Seeded PRNG position selection is **not** encryption.

## Machine-learning approach

The research workflow prepares labeled **cover** and **stego** PNGs, extracts image statistics, and compares conventional machine-learning classifiers. The project explored **SVM** and **Random Forest** with source-disjoint training, validation, and evaluation splits.

The deployed saved SVM is the **18-feature model** used in the independent evaluation described below. Later research notebooks also explore additional residual-based features (24 total), but that exploration should not be confused with the deployed `svm_steganalysis_v1` artifact.

A statistical ML prediction and format-specific V2 extraction answer **different questions**:

- **Steganalysis:** Does the image resemble the stego examples learned by the model?
- **Extraction:** Can the program recover a payload that follows this project's V2 format and passes CRC32 validation?

Neither task guarantees success for arbitrary steganography algorithms or image sources.

## Independent evaluation

The recorded independent evaluation used **100 previously unseen original UCID cover sources**, each paired with six generated stego variants: Sequential and PRNG at **5%, 15%, and 30%** payload. This yielded **700 evaluated images**: 100 covers and 600 stegos. These seven related samples per source should not be interpreted as 700 independent original photographs.

| Metric | Result |
| --- | ---: |
| Overall accuracy | 76.43% |
| Balanced accuracy | 84.17% |
| Macro F1 | 0.6887 |
| Cover false-positive rate | 5.00% |

Confusion matrix (rows = actual, columns = predicted; order = Cover, Stego):

| Actual / Predicted | Cover | Stego |
| --- | ---: | ---: |
| Cover | 95 | 5 |
| Stego | 160 | 440 |

### Stego detection rate by payload

Each rate below is based on **100 stego images** in the corresponding group.

| Payload | Sequential LSB | PRNG-based LSB |
| --- | ---: | ---: |
| 5% | 62% | 17% |
| 15% | 97% | 73% |
| 30% | 98% | 93% |

**Interpretation:** Detection becomes harder as the payload decreases, especially for **PRNG at 5%**. The numbers measure this specific model and synthetic V2 embedding setup, **not** universal steganography detection accuracy or per-image confidence.

## Project layout

```text
image-steganography/
├── app.py                       # Streamlit interface
├── requirements.txt             # Runtime dependencies
├── .streamlit/                  # UI theme settings (when present)
├── src/
│   ├── embedding.py             # Standalone V2 embedding
│   ├── extraction.py            # V2 payload recovery / CRC32
│   ├── features.py              # Feature extraction
│   ├── steganalysis.py          # Saved-model inference
│   └── analyze.py               # Integrated detection / extraction
├── models/
│   ├── svm_steganalysis_v1.joblib
│   └── svm_steganalysis_v1.json
├── tests/
│   ├── test_extraction.py
│   ├── test_embedding_integration.py
│   └── test_embedding_edge_cases.py
├── notebooks/
│   ├── 01_embedding.ipynb
│   ├── 02_extraction.ipynb
│   ├── 03_dataset_preparation.ipynb
│   ├── 04_feature_extraction.ipynb
│   ├── 05_ml_models.ipynb
│   └── 06_independent_evaluation.ipynb
└── dataset/                     # Research data; may be excluded from Git
```

Other local project files and experimental outputs may exist. The application does not require the full raw UCID dataset for routine use.

## Running tests

From the project root on Windows:

```powershell
.\.venv\Scripts\python.exe -m tests.test_extraction
.\.venv\Scripts\python.exe -m tests.test_embedding_integration
.\.venv\Scripts\python.exe -m unittest tests.test_embedding_edge_cases -v
```

These tests cover basic V2 extraction, sequential/PRNG integration, UTF-8 recovery, CRC32 verification, and relevant edge cases. They do **not** by themselves establish that the ML classifier generalizes to all image formats or unseen steganography schemes.

## Reproducing the research

Research dataset generation and modeling are documented in the numbered Jupyter notebooks. Reproducing all experiments requires the appropriate input image dataset, generated cover/stego files, feature CSVs, compatible Python dependencies, and the notebook-specific setup.

The UCID-derived data used in training and evaluation was prepared as 256 × 256 RGB PNGs. Source identities were kept separate across the data partitions used for ML experimentation. Do not train or tune on independent-evaluation images after using them for the reported final evaluation.

Large raw image folders and generated samples should generally **not be committed to Git**. Instead, document their source, preparation steps, and reproducible selection settings. For everyday application use, download only the code, dependencies, and trained model artifact.

## Known limitations

1. **Restricted ML input domain:** The current SVM is validated only for 256 × 256 RGB PNGs prepared under the experimental setup.
2. **Weak low-payload PRNG detection:** On independent 5%-payload PRNG examples, detection was 17%.
3. **Format-specific extraction:** The V2 extractor recovers messages made using the compatible `STEG` V2 format, not every possible steganography method.
4. **Seed dependence:** PRNG extraction requires the correct seed.
5. **Lossless output requirement:** Modifying the image or converting it to JPEG may destroy the payload.
6. **Not secure encryption:** CRC32 is not a security primitive, and the hidden message is not encrypted.
7. **Experimental generalization:** Results from UCID-derived synthetic cover/stego images may differ for real-world image distributions or other embedding implementations.

## Collaboration and version control

Development used feature branches for embedding and extraction, followed by integration testing on `integration/v2`. Merge work into `develop` and subsequently `main` only after reviewing conflicts, tests, and changed files. Avoid committing raw UCID images, local virtual environments, caches, and temporary test images.

## License

See the repository's [`LICENSE`](LICENSE) file.
