# Scryfall Art Tagger

A convolutional neural network that predicts [Scryfall Tagger](https://tagger.scryfall.com/) art tags (e.g. `sword`, `fire`, `solo`, `oil paint`) from Magic: The Gathering card artwork. This is one of several analyses in this repository; see the [repository README](../README.md) for the others and for the shared data.

See [PROJECT_PLAN.md](PROJECT_PLAN.md) for the feasibility analysis and full plan.

## Requirements

- Windows 10/11 (Linux/macOS also work; adjust the activation commands)
- Python 3.13
- An NVIDIA GPU with a recent driver (developed on an RTX 3060, 12 GB). Training works on CPU but is far slower.
- ~5 GB free disk space (PyTorch ≈ 3 GB, resized images ≈ 1 GB)

## Setup

These steps use the shared virtual environment at the **repository root** (`.venv/`, next to this folder). Run steps 1–6 from the repository root.

### 1. Create the virtual environment

Skip this if `.venv/` already exists.

```powershell
python -m venv .venv
```

### 2. Activate it

PowerShell:
```powershell
.venv\Scripts\Activate.ps1
```
If PowerShell refuses with "running scripts is disabled on this system", run this once, then try again:
```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

Command Prompt: `.venv\Scripts\activate.bat`
Git Bash: `source .venv/Scripts/activate`

Your prompt should now start with `(.venv)`. Run `deactivate` to leave the environment.

### 3. Install PyTorch with CUDA

PyTorch must come from PyTorch's own package index; the default `pip install torch` gives a **CPU-only** build.

```powershell
python -m pip install --upgrade pip
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128
```

### 4. Install the remaining packages

```powershell
pip install -r art_tagger/requirements.txt
```

### 5. Verify the GPU is visible

```powershell
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
```
This should print `True NVIDIA GeForce RTX 3060` (or your GPU). If it prints `False`, see Troubleshooting.

### 6. Register the Jupyter kernel (for notebooks)

```powershell
python -m ipykernel install --user --name cs5830-final --display-name "Python (cs5830-final)"
```
In VS Code, open a notebook and choose **Python (cs5830-final)** from the kernel picker (top right).

## Data

This analysis reads two raw files from the shared `data/` folder at the repository root. The repository README explains where to download them:

- `unique-artwork-*.jsonl`: one entry per unique illustration, with its `art_crop` image URL
- `art-tags-*.jsonl`: Scryfall Tagger illustration tags and their hierarchy

Everything this analysis generates stays inside `art_tagger/`. Downloaded images go to `art_tagger/images/`, which is git-ignored.

> Card art is © Wizards of the Coast and the individual artists. Downloaded images are used for coursework only. Do not commit or redistribute them.

## Running the pipeline

With the virtual environment activated, run these **from the `art_tagger/` folder** (`cd art_tagger`). Each script's `--help` lists its options.

| Step | Command | Output (in `outputs/`) |
|---|---|---|
| 1. Build label table | `python -m src.build_labels` | `artworks.parquet`, `tag_stats.csv`, `vocab.json` |
| 1. Exploratory analysis | open `notebooks/eda.ipynb` | figures in `figures/` |
| 3. Download images | `python -m src.download` | `../images/<illustration_id>.jpg`, `download_failures.csv` |
| 3. Find near-duplicates | `python -m src.find_duplicates` | `duplicate_groups.csv`, `phash.csv`, `figures/duplicate_examples.png` |
| 2. Split again, keeping duplicates together | `python -m src.make_split` | `split.csv`, `split_summary.csv` |

Steps 2 and 3 circle back on each other. The split can be made before any images exist, but once the images are downloaded and near-duplicates found, re-run `make_split` so that each duplicate group lands in a single split. With the same seed, the result changes only where duplicate groups force it to.

**Downloading:** try `python -m src.download --limit 200` first. The full run fetches ~54k images from Scryfall's image CDN in about 15–20 minutes with 8 parallel connections, and the result is about 1.8 GB. The script can be resumed: it skips images that already exist, so re-run it to continue an interrupted download or to retry failures. Each image is resized so its short side is 256 px. Most art crops come out about 350×256, and full-art and showcase printings come out portrait, about 256×600.

| 4. Check the data pipeline | `python -m src.dataset` | `figures/augmentation_preview.png`, loader throughput |

**Dataset and loaders (`src/dataset.py`):** training and evaluation code imports these; nothing needs to be run to produce them. `python -m src.dataset` is only a self-test.

- `load_vocab(min_count=300, top_k=None)` picks the label set straight from `tag_stats.csv`, so the 100-, 300- and 500-tag experiments don't need `build_labels` to be re-run.
- `make_loader(split, vocab, batch_size, train=...)` returns a DataLoader for `"train"`, `"val"`, `"test"` or `"artist_test"`.
- **Each batch** is `(images, targets, mask)`.
  - `images` are **uint8**. Normalize them on the GPU with `to_model_input(images, "cuda")`.
  - `mask` is 0 where a label is unknown for that sample. Multiply the per-element loss by it.
- **Images and augmentation:**
  - Images are 224×304 (height × width), about the 4:3 shape of the art crops. Each one is a crop of the image's aspect-correct window, so the art is never stretched; for portrait full-art images that window is a horizontal band.
  - Training crops a random window covering 70–100% of the area. Evaluation takes the centred full window.
  - Training flips images horizontally. A flip swaps the `left-facing` and `right-facing` labels and masks `left-handed`, since the vocabulary has no `right-handed` tag. These rules are in `src/tag_curation.py`.
  - Hue and saturation are never changed, because that would corrupt colour tags. Mild brightness and contrast jitter is available with `color_jitter=0.1` and is off by default.
- Illustrations with no tag in the chosen vocabulary are dropped.
- **Throughput:** about 1,600 images/s with 8 workers on a 12-core CPU, well above what a ResNet-50 consumes.

| 5. Cache frozen CNN features | `python -m src.extract_features` | `features/resnet50.npz` (~220 MB, git-ignored) |
| 5. Baselines | `python -m src.baselines` (add `--top-k 100` for the 100-tag vocabulary) | `results/baselines.csv`, `results/per_tag_ap_<n>tags.csv` |

**Baselines (`src/baselines.py`):** the scores the fine-tuned model in step 6 must beat.

- **Frequency prior:** every image gets each tag's training-set prevalence as its score.
- **Linear and MLP heads:** trained on frozen ImageNet ResNet-50 features. Feature extraction takes ~1.5 min on the GPU; each head trains in seconds to a minute.
- **Thresholds:** per-tag decision thresholds are tuned for F1 on `val` and applied unchanged to `test` and `artist_test`.
- **Metrics:** computed with scikit-learn, through thin wrappers in `src/metrics.py`. The headline metric is mAP. Accuracy is useless here: predicting no tags at all would be ~97% accurate.

Results on `test`:

| Method | 100 tags: mAP | 100 tags: micro-F1 | 376 tags: mAP | 376 tags: micro-F1 | 376 tags: P@5 |
|---|---|---|---|---|---|
| Frequency prior | 0.071 | 0.133 | 0.026 | 0.051 | 0.288 |
| ResNet-50 features + linear | 0.282 | 0.401 | 0.176 | 0.334 | 0.457 |
| ResNet-50 features + MLP | **0.302** | **0.418** | **0.198** | **0.350** | **0.483** |

On `artist_test` (unseen artists), mAP is about 10% lower: 0.273 for 100 tags and 0.173 for 376. Measured precision is pessimistic, because many true tags are missing from the labels (PROJECT_PLAN §3.5).

| 6. Fine-tune a pretrained CNN | `python -m src.train --model resnet50 --name resnet50_376tags` | `results/models.csv`, `results/per_tag_ap_<run>.csv`, `runs/<run>/`, `checkpoints/<run>/best.pt` |
| 6. From-scratch CNN (comparison) | `python -m src.train --model small_cnn --name small_cnn_376tags --epochs 40 --patience 6` | same |

**Training (`src/train.py`, models in `src/model.py`):**

- **Models:**
  - `resnet50`, `convnext_tiny`, `efficientnet_b0`: torchvision ImageNet-pretrained backbones with a new linear head.
  - `small_cnn`: a 4.9M-parameter VGG-style CNN trained from scratch. It measures how much ImageNet pretraining contributes.
- **Loss:** masked binary cross-entropy. The head's bias starts at each tag's log-odds prevalence. `--loss asl` (asymmetric loss) and `--pos-weight-max` are available. On the frozen features neither beat plain BCE, so BCE is the default.
- **Optimiser:** AdamW.
  - Learning rates: 1e-4 for the backbone, 1e-3 for the head.
  - Weight decay: 0.01, not applied to biases or norm layers.
  - Schedule: 1 epoch of linear warmup, then cosine decay. bf16 mixed precision.
- **Stopping and checkpoints:** training stops early when val mAP has not improved for `--patience` epochs. The best epoch's weights are saved and evaluated, with thresholds tuned on `val`.
- **Monitoring:** watch training with `tensorboard --logdir outputs/runs`. `--limit-batches 20 --epochs 2` gives a quick smoke test.
- **Time:** on an RTX 3060, a ResNet-50 epoch takes about 2.5 min and a `small_cnn` epoch about 2 min.

Results (376 tags):

| Model | test mAP | test micro-F1 | test P@5 | artist_test mAP | Best epoch |
|---|---|---|---|---|---|
| Frequency prior | 0.026 | 0.051 | 0.288 | 0.025 | – |
| From-scratch CNN (`small_cnn`) | 0.168 | 0.326 | 0.471 | 0.150 | 38 / 40 |
| ResNet-50 frozen features + MLP | 0.198 | 0.350 | 0.483 | 0.173 | – |
| ResNet-50 fine-tuned | **0.289** | **0.434** | **0.565** | **0.250** | 5 |

- **Fine-tuning:** test mAP rises 46% over the best frozen-feature baseline, from 0.198 to 0.289.
  - The model peaks at epoch 5. After that, val loss rises while train loss keeps falling, so the model overfits. Stronger augmentation or regularisation is the obvious next lever.
- **From-scratch CNN:** reaches 0.168, below even the frozen ImageNet features. It was still improving slowly when the cosine schedule ended, so it underfits rather than overfits.
- **Unseen artists:** every model loses about 10–13% mAP on `artist_test`.

| 7. Evaluation and error analysis | `python -m src.evaluate --run resnet50_376tags` (add `--split artist_test` for the unseen artists) | `results/comparison_<n>tags.csv`, `results/tag_analysis_<run>.csv`, `results/category_summary_<run>.csv`, `results/audit_false_positives_<run>.csv`, figures in `figures/<run>/` |

**Evaluation (`src/evaluate.py`):** reads the saved `scores.npz`, so it takes about a minute. Only the Grad-CAM figure runs the model.

- **Comparison and per-tag results:**
  - a side-by-side comparison of every baseline and trained run;
  - each tag's AP against its training frequency;
  - the 15 best and 15 worst tags;
  - mean AP for each tag category. The categories (`count`, `media & style`, `composition`, `setting`, `creature & figure`, `object & detail`) are defined in `src/tag_curation.py`.
- **Confident errors:**
  - false positives: the tag is predicted with p ≈ 1 but is not in the labels;
  - false negatives: the tag is in the labels but predicted with p ≈ 0.
  - Each list has at most one error per image and two per tag, so one confusing tag can't fill the whole list.
- **Missing-label audit:**
  - The 50 most confident false positives are written to `audit_false_positives_<run>.csv`, along with numbered image sheets (`figures/<run>/audit_false_positives_*.png`).
  - Fill in the `verdict` column (`correct` / `wrong` / `unsure`) and optionally `note`. Re-running the script keeps both columns.
- **Figures:** a grid of random test images showing predicted vs. labelled tags, and Grad-CAM heatmaps (`pytorch-grad-cam`) for a few tags.

Findings for `resnet50_376tags` on `test`:

- **AP and tag frequency:** AP rises with how often a tag appears in training (Spearman ρ = 0.43), but frequency is not the whole story.
  - Distinctive visual tags do well even when rare: `word-art-title` (314 training images) has AP 0.79, and `monochromatic` 0.77.
  - Small or subtle details do poorly: `white eye`, `glove`, `fist`, `barefoot` and `tattoo` all score AP < 0.06.
- **By category:** creatures and figures are easiest (mAP 0.40). Composition tags are hardest (0.19), followed by counts (0.22).
- **Confident false positives are mostly missing labels.** Among the 50 most confident ones (p > 0.988), a first pass by eye found:
  - 40 where the tag is actually correct, for example visible text tagged `written language`, a sword tagged `blade`, or a beach tagged `sand`;
  - 7 that are unclear;
  - 3 genuine mistakes.
  - So measured precision understates the model (PROJECT_PLAN §3.5).
- **Confident false negatives are mostly labels a model can't be expected to see.** They fall into three kinds:
  - **Tiny or background details:** a river under a thopter, statues behind a beast, a pirate drawn on a playing card inside the art.
  - **Tags inherited from named characters:** an Edosian crew member brings in `multiple arms`, and an Ajani plush brings in `leonin`.
  - **Occasional plain labelling errors.**
- **Grad-CAM:** the heatmaps land on the right evidence, such as sword blades, candle flames and tails. `solo` looks at the single central figure.

### What each output contains

- **`artworks.parquet`**: one row per illustration. It holds card metadata, the `art_crop` URL, the tags applied directly (`direct_tags`), and those tags plus all their ancestors in the tag hierarchy (`tags`).
- **`tag_stats.csv`**: every tag with its frequency, hierarchy depth, and the reason it was excluded from training, if it was. The exclusion rules are in `src/tag_curation.py`.
- **`vocab.json`**: the tags used as training labels (default: non-excluded tags on ≥ 300 illustrations).
- **`split.csv`**: the split for every illustration. Every experiment uses this file, so results are comparable.
  - `train` / `val` / `test` (~80/10/10 of the non-held-out data): made by iterative stratification, so each tag's frequency is nearly equal across the three. The split stratifies on every usable tag with ≥ 100 illustrations, not on one vocabulary. Experiments with 100-, 300- or 500-tag vocabularies therefore all share the same split.
  - `artist_test` (~5%): every illustration by 211 randomly chosen artists, none of whom appear in the other splits. It tests whether the model generalises to unseen artists' styles. Artists with more than 150 illustrations are never held out.
- **`split_summary.csv`**: each vocabulary tag's count and prevalence in every split.
- **`duplicate_groups.csv`**: groups of illustrations whose images are near-identical (perceptual-hash distance ≤ 6 of 64 bits). Most are color and black-and-white printings of the same art (e.g. *Innistrad: Double Feature* vs. the original sets) or recolored Alchemy variants. `make_split` keeps each group together, so a copy of a training image never ends up in the test set.
- **`results/models.csv`**: test metrics for each training run, one row per run and split. Re-running a run name replaces its rows. `results/per_tag_ap_<run>.csv` holds each tag's AP, F1 and tuned threshold.
- **`runs/<run>/`**: `config.json` (the run's command-line arguments), the per-epoch `log.csv`, TensorBoard events, and `scores.npz` with predicted probabilities, labels and ids for `val`, `test` and `artist_test`. Use `scores.npz` for later error analysis without re-running the model.
- **`checkpoints/<run>/best.pt`**: the best epoch's weights, plus the tag list and training arguments (git-ignored).

## Project layout

```
art_tagger/
  src/               Python modules and scripts (run as `python -m src.<name>`)
    paths.py         all file locations (shared data folder, outputs, images)
    tag_curation.py  hand-curated tag exclusion rules and flip-augmentation rules
    build_labels.py  step 1: label table and vocabulary
    make_split.py    step 2: train/val/test/artist_test split
    download.py      step 3: resumable, resized art-crop download
    find_duplicates.py  step 3: perceptual-hash near-duplicate groups
    dataset.py       step 4: vocabulary, Dataset, augmentation, DataLoaders
    metrics.py       metric wrappers around scikit-learn, plus precision/recall@k
    extract_features.py  step 5: cache frozen pretrained CNN features
    baselines.py     step 5: frequency prior, linear and MLP heads
    model.py         step 6: pretrained backbones with a tag head, from-scratch SmallCNN
    train.py         step 6: training loop, early stopping, final evaluation
    evaluate.py      step 7: comparison tables, per-tag analysis, confident errors, audit, Grad-CAM
  notebooks/         exploration and results notebooks
  outputs/           label tables, splits, metrics, figures, checkpoints
  images/            downloaded art crops (git-ignored; created in step 3)
  PROJECT_PLAN.md    feasibility analysis and step-by-step plan
  requirements.txt   Python dependencies (PyTorch installed separately)
```

## Troubleshooting

- **`torch.cuda.is_available()` is `False`:** check `pip show torch`. If the version has no `+cu128` suffix, you have the CPU build: `pip uninstall torch torchvision`, then repeat setup step 3. Also confirm `nvidia-smi` works (update the NVIDIA driver if not).
- **`ModuleNotFoundError: No module named 'src'`:** run the scripts from inside `art_tagger/`, not from the repository root.
- **`python` runs the wrong interpreter:** make sure the environment is activated (`(.venv)` in the prompt), or call it directly: `..\.venv\Scripts\python` (from `art_tagger/`).
- **DataLoader hangs or crashes in a notebook on Windows:** Dataset classes must be defined in a `.py` file under `src/` and imported, not defined in a notebook cell, when `num_workers > 0`.
