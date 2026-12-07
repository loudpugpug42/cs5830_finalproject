# Automatic Scryfall Art Tagging with a CNN — Feasibility & Plan

## 1. What the data actually looks like

Measured directly from the two files in `data/`:

| Fact | Value |
|---|---|
| Tags in `art-tags-*.jsonl` | 11,874 (all of type `illustration`) |
| Tags with ≥ 1 / ≥ 100 / ≥ 500 / ≥ 1000 tagged artworks (direct tags only) | 11,615 / 864 / 167 / 71 |
| Same counts after propagating parent tags (see §3.3) | — / 1,180 / 319 / 163 |
| Most common tags | digital painting (16.6k), solo (9.3k), artist signature (9.3k), human (7.2k), loose lips (6.6k), tail, female, oil paint, male, outdoor, tree, sword… |
| Entries in `unique-artwork-*.jsonl` | 55,824 cards → 57,065 distinct `illustration_id`s (when both faces of double-faced cards are counted) |
| Artworks with ≥ 1 tag | 54,160 (2,905 have none) |
| Tags per artwork | median 9, mean 9.1 |
| Tagging weights | 97.3% `median`. `weak`, `strong` and `very_strong` are rare, so the weights carry almost no signal |
| Cards with no top-level `image_uris` | 3,641 (double-faced cards; the images are in `card_faces[i].image_uris`) |
| Image status | 54,209 high-res scans, 1,603 low-res, 12 placeholders |
| Tag hierarchy | 8,662 tags have parents; depth up to 19 levels; no dangling parent IDs |

Join key: each tag's `taggings[].illustration_id` matches the artwork file's `illustration_id` (or `card_faces[i].illustration_id`).

## 2. Is this practical on consumer hardware?

**Yes.** This machine is well above what the project needs.

- **GPU:** NVIDIA RTX 3060 with 12 GB VRAM. That is plenty to fine-tune a ResNet-50, EfficientNet-B0/B3 or ConvNeXt-Tiny at around 224–320 px with mixed precision.
  - ⚠️ **The installed PyTorch (`2.9.0+cpu`) is CPU-only, so it cannot use the GPU yet.** Reinstall the CUDA build, e.g.
    `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128`
    and confirm `torch.cuda.is_available()` returns `True`.
- **Storage:** about 425 GB free. A sample `art_crop` JPEG was ~66 KB, so all ~57k art crops are **≈ 3.7 GB** raw. If you resize each image to ~256 px on the short side as you download it, the total drops to **≈ 1 GB**. Storage is not a concern.
- **Download time:** images come from the `cards.scryfall.io` CDN, not the rate-limited API. With 8–16 concurrent requests, expect roughly **30–90 minutes**, depending on your connection. Do it once, in a resumable script.
- **Training time (rough estimates):**
  - Frozen-backbone baseline (extract features once, then train a linear or MLP head): a few minutes.
  - Full fine-tune of a ResNet-50-class model at 224 px on ~45k training images: about 3–5 min per epoch. 15–25 epochs therefore take **about 1–2 hours**.
- **CPU/RAM:** 12 cores is enough to keep the GPU fed, provided the images are pre-resized so JPEG decoding stays cheap.

## 3. Issues I foresee, and suggestions

### 3.1 Use `art_crop`, not the full card image
The full card image includes the frame, text box, set symbol and mana cost. The model would learn from those instead of the art. The frame style also leaks the card's era, which would let the model "cheat" on tags like `oil paint` or `digital painting`. `art_crop` is the illustration only, about 626×457 (landscape, roughly 4:3).

### 3.2 Reduce the label space, a lot
Tags with fewer than ~100 examples cannot be learned well from 50k images, and over 10,000 of the 11.6k tags fall below that. Recommendations:
- **First iteration:** the top ~100 tags.
- **Main model:** tags with **≥ 300–500 positives** after hierarchy propagation, which is roughly **200–400 tags**.
- Report how per-tag performance falls as frequency drops. This makes a good analysis section.

### 3.3 Handle the tag hierarchy
Taggers usually apply only the most specific tag. An artwork tagged `rashida scalebane` is not explicitly tagged with that tag's parents (character, human, and so on). Without propagation, an image of a human that only carries a specific character tag counts as a *negative* for `human`, which is label noise.
- **Propagate ancestors** so each artwork also gets every parent of its tags. This raises `human` from 7.2k to 13.7k examples, for instance.
- After propagation, **drop pure "category container" tags** that don't describe anything visible, such as `plane`, `planar origin`, `art media`, `location` and `pose`. Also drop near-duplicates (`signature` vs `artist signature`).

### 3.4 Some tags are hard or impossible to see in the image
Plan to curate the vocabulary by hand. Scanning ~300 labels takes about 30 minutes.
- **Lore/setting tags** such as `dominaria`, `ravnica`, `innistrad` and `* (origin)`. These are partly learnable from style, but many depend on context outside the image. You can keep them as an interesting "hard" group or drop them.
- **Tiny details** such as `artist signature` and `creation date` (a date written in the art). These are hard at 224 px, which is another interesting failure case.
- **Named characters** are fine-grained identity recognition with few examples each; exclude them.
- Most of the common tags are clearly visual and learnable: `solo`, `two figures`, `no one`, `loose lips` (open mouth), `tail`, `wing`, `sword`, `fire`, `tree`, `cloudy sky`, `dutch angle`, `monochromatic`.

### 3.5 Missing labels: an untagged image is not a confirmed negative
Tagger is crowdsourced and incomplete. With a median of 9 tags per image, many true tags are surely missing, so a "false positive" from the model may actually be correct. Consequences:
- Your measured precision will be **pessimistic**. Say so in the write-up, and consider hand-checking ~50 "false positives" to estimate how often the model is right and the labels are wrong.
- Consider a loss that is more tolerant of missing positives, such as **Asymmetric Loss (ASL)**, or simply down-weighting negatives.

### 3.6 Class imbalance
Even the most common tag appears in under 30% of images, and most kept tags will be at 1–5%. Plain accuracy is meaningless here: predicting "no tags" for everything scores ~97%.
- Loss: `BCEWithLogitsLoss` with `pos_weight`, or ASL / focal loss.
- **Tune a decision threshold per tag** on the validation set instead of using 0.5 everywhere.
- Metrics: **mean Average Precision (mAP)** as the headline metric, plus macro/micro F1 and precision@k / recall@k. Always compare against a **frequency-prior baseline**, which predicts each tag at its base rate.

### 3.7 Data augmentation can corrupt labels
- **Horizontal flip turns `left-facing` into `right-facing`.** Either swap those labels when flipping, drop those two tags, or disable flipping.
- **Colour jitter / grayscale** would corrupt colour-dependent tags (`monochromatic`, `black hair`, hair-colour tags, `fire`, `glow`). Keep colour augmentation mild or turn it off.
- Mild random-resized crops (scale ≥ 0.7) are safe for most tags. Aggressive crops could remove the one figure that justifies `solo`, or cut figures out of `three figures`.

### 3.8 Duplicates and leakage between train and test
- Split by `illustration_id`, never by card.
- Exclude `layout == "art_series"` (2,678 entries). These are art cards that often duplicate an illustration that is already in the dataset.
- Optionally run a perceptual hash (`imagehash`) over the downloaded images and keep near-duplicates on the same side of the split.
- Optional stricter test: also hold out a set of artists. This shows whether `oil paint` / `digital painting` are learned as media or just as "artist identity."

### 3.9 Data-cleaning details
- For double-faced cards, take each face's `image_uris.art_crop` and `illustration_id`. That adds ~3.5k images.
- Drop the 12 `placeholder` images. The 1,603 `lowres` images are fine to keep after resizing.
- Drop the 2,905 artworks with no tags. Untagged most likely means "nobody tagged it", not "nothing to tag".
- Ignore the tag `weight` field. It is almost always `median`.

### 3.10 Windows-specific pitfalls
- With `num_workers > 0`, PyTorch `DataLoader` on Windows uses process spawning. **Define the Dataset class in a `.py` module and import it into the notebook**, not inside a notebook cell, or the workers will crash or hang. In plain scripts, guard the entry point with `if __name__ == "__main__":`.
- Pre-resizing the images (step 3 below) is what keeps the data loader from bottlenecking the GPU.

### 3.11 Etiquette and copyright
- Send a descriptive `User-Agent` with every download request. Use a bounded number of concurrent connections (~8–16), retry with backoff, and skip files that already exist so the script can be resumed.
- The artwork is copyrighted by Wizards of the Coast and the artists. Using it for a class project is fine, but **don't redistribute the downloaded image dataset**, for example by committing it to a public repo. Share the download script instead.

### 3.12 "CNN from scratch" vs. transfer learning
Fifty thousand images is small for learning hundreds of labels from scratch. **Fine-tune an ImageNet-pretrained CNN** (ResNet-50, EfficientNet or ConvNeXt-Tiny from `torchvision` or `timm`). If the class wants a from-scratch CNN, train a small one as a **comparison baseline**. The gap between it and the pretrained model is a good result to report.

## 4. Step-by-step plan

### Step 0 — Environment
1. Create a virtual environment and install the CUDA build of PyTorch/torchvision (§2), plus `pandas`, `numpy`, `scikit-learn`, `pillow`, `requests` (or `aiohttp`), `tqdm`, `matplotlib`, and optionally `timm` and `imagehash`.
2. Verify that `torch.cuda.is_available()` is `True` and that the GPU is the RTX 3060.
3. Layout. The repository is shared with other analyses of Magic cards, so this analysis lives in its own folder, and the raw bulk files are shared at the root:
   ```
   <repo>/
     data/                raw Scryfall jsonl, shared by all analyses (git-ignored)
     art_tagger/
       images/            downloaded, resized art crops (git-ignored)
       src/               dataset.py, model.py, train.py, download.py
       notebooks/         eda.ipynb, results.ipynb
       outputs/           label tables, checkpoints, metrics, figures
   ```

### Step 1 — Build the label table (no images needed yet)
1. Load both jsonl files. Build `illustration_id → {art_crop_url, artist, set, layout, released_at, image_status}`, handling `card_faces` for double-faced cards.
2. Filter: drop `art_series`, "Double-Faced Substitute Card" tokens (faded art behind a checklist frame), `placeholder` images and illustrations without an `art_crop` URL.
3. Build `illustration_id → set(tag_ids)` from `taggings`, then **propagate ancestors** through `parent_ids`. Memoise this, since the hierarchy is up to 19 levels deep.
4. Count positives per tag. Select the vocabulary: frequency ≥ threshold (start with the top 100, then expand to ≥ 300–500), minus hand-curated non-visual, category and character tags (§3.3–3.4).
5. Drop artworks with zero tags in the vocabulary.
6. Save `outputs/labels.parquet` (illustration_id, URL, artist, and a multi-hot vector or list of tag indices) and `outputs/vocab.json`.
7. **EDA for the report:** tag-frequency distribution (log scale), tags per image, tag co-occurrence heatmap for the top ~30 tags, and per-set and per-artist counts.

### Step 2 — Train / validation / test split
1. Split ~80/10/10 by `illustration_id`. To keep tag frequencies balanced across splits, use **iterative stratification** (`iterative-stratification` package, `MultilabelStratifiedShuffleSplit`).
2. Optionally create a second test set that holds out whole artists (§3.8).
3. Save the split assignment to disk so every experiment uses the same split.

### Step 3 — Download images (resumable)
1. Write `src/download.py`. It should use a thread pool of ~8–16 workers and a `requests.Session` with a descriptive User-Agent, and retry with exponential backoff.
2. For each `illustration_id`, skip it if `images/<id>.jpg` already exists. Otherwise download `art_crop`, **resize so the short side is 256 px** (keeping the aspect ratio), and save as JPEG quality ~90. Total ≈ 1 GB.
3. Log failures to a CSV and re-run the script to retry them.
4. Test it on 200 images first, then run the full download (~30–90 min) in the background.
5. Optional: compute perceptual hashes and merge near-duplicate groups into the same split.

### Step 4 — Dataset and DataLoader
1. In `src/dataset.py`, the `Dataset` reads the image and the multi-hot label vector.
2. Training transforms: resize to e.g. 224×304 (keeping roughly the 4:3 aspect; CNNs accept non-square input) or random-resized crop to 224² with scale (0.7, 1). Use horizontal flip *with left/right label swapping*, no strong colour jitter, and ImageNet normalisation.
3. Evaluation transforms: deterministic resize and centre crop.
4. Use `num_workers` of 6–8 and `pin_memory=True`. Import the Dataset from the module (§3.10).

### Step 5 — Baselines
1. **Frequency prior:** predict each tag's base rate and compute mAP and F1. This is the floor to beat.
2. **Frozen pretrained features + linear head:** run a pretrained ResNet-50 once over all images, cache the 2048-d features, and train a logistic-regression or MLP head. This is fast and usually surprisingly strong.
3. *(Optional)* **Small CNN from scratch** (4–6 conv blocks), for the course's "build a CNN" angle.

### Step 6 — Fine-tune the main model
1. Load a pretrained ResNet-50 / EfficientNet-B3 / ConvNeXt-Tiny and replace the classifier with `Linear(features, n_tags)`.
2. Loss: `BCEWithLogitsLoss(pos_weight=…)` with the weight clipped to e.g. ≤ 20. Optionally try Asymmetric Loss.
3. Optimiser: AdamW with a lower learning rate for the backbone (~1e-4) than for the head (~1e-3), cosine schedule with warmup, and mixed precision (`torch.autocast` + `GradScaler`). Batch size 64–128.
4. Option: train the head alone for 1–2 epochs, then unfreeze the whole network.
5. Each epoch, track validation mAP. Keep the best checkpoint and use early stopping.
6. Log experiments (CSV or TensorBoard): model, image size, loss, vocabulary size, mAP.

### Step 7 — Thresholds and evaluation
1. On the validation set, choose a per-tag threshold that maximises F1.
2. On the test set, report:
   - mAP, macro-F1, micro-F1 and precision@5 against all baselines
   - **AP vs. tag frequency** scatter plot
   - best and worst 15 tags, grouped by category (count, objects, media, setting, composition)
3. **Missing-label audit:** sample ~50 high-confidence "false positives", inspect them by eye, and report what fraction are actually correct.
4. Qualitative figure: a grid of test images with predicted tags vs. true tags.
5. Optional: Grad-CAM heatmaps for a few tags (`sword`, `fire`, `tail`) to show where the model looks.

### Step 8 — Experiments worth reporting (pick 2–3)
- Vocabulary size (100 vs. 300 vs. 500 tags) vs. mAP
- Ancestor propagation on vs. off
- Frozen features vs. full fine-tune vs. from-scratch CNN
- Image resolution (224 vs. 320), which especially affects `artist signature` and `creation date`
- Random split vs. held-out-artist split

### Step 9 — Write-up
Cover the problem and dataset, the label-noise and missing-label discussion, the methods, the results tables and figures, failure analysis, limitations, and future work (CLIP/ViT backbones, hierarchy-aware losses, active learning to help Scryfall taggers).

## 5. Rough time budget

| Step | Effort |
|---|---|
| 0–2 Environment, label table, EDA, split | 1 day |
| 3 Download | ~1 hour wall-clock (unattended) |
| 4–5 Data pipeline and baselines | 1 day |
| 6 Fine-tuning and iteration | 1–2 days (each training run ≈ 1–2 h) |
| 7–9 Evaluation and write-up | 1–2 days |
