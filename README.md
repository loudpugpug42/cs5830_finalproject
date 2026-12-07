# Magic: The Gathering Card Analysis

CS 5830 final project: several analyses of Magic: The Gathering cards, built on Scryfall data. Each analysis lives in its own folder, with its own README, code, dependencies and outputs.

## Analyses

| Folder | Question | Methods |
|---|---|---|
| [art_tagger/](art_tagger/) | Can a CNN predict Scryfall Tagger art tags (`sword`, `fire`, `solo`, `oil paint`, ...) from card artwork? | Multi-label image classification, transfer learning (PyTorch) |
| *(add yours)* | | |

## Repository layout

```
<repo>/
  README.md          this file: overview and shared setup
  data/              raw Scryfall bulk files, shared by all analyses (git-ignored)
  art_tagger/        art-tag classifier (see its README)
  <other analysis>/  one folder per analysis
```

## Shared data

The raw data is not committed. Download the Scryfall bulk files your analysis needs into `data/` at the repository root. Analyses should read from `data/` but never write to it; generated files go in the analysis's own folder.

| File | Source | Used by |
|---|---|---|
| `unique-artwork-*.jsonl` | **Unique Artwork** bulk file, https://scryfall.com/docs/api/bulk-data | art_tagger |
| `art-tags-*.jsonl` | Scryfall Tagger bulk export of illustration tags | art_tagger |

Scripts find files by glob, so the timestamp in a filename doesn't matter. If you add a new data file, add a row to this table.

## Python environment

Each analysis lists its own dependencies in its folder's `requirements.txt`. The simplest setup is one virtual environment at the repository root, with the requirements of every analysis you want to run installed into it:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1          # Git Bash: source .venv/Scripts/activate
pip install -r art_tagger/requirements.txt
```

Some analyses need extra steps first. For example, art_tagger needs the CUDA build of PyTorch; see each analysis's README.

## Adding an analysis

1. Create a top-level folder for it, using a short `snake_case` name.
2. Give it a `README.md` covering what it does, its setup, and how to run it, plus a `requirements.txt`.
3. Keep code, notebooks and outputs inside that folder, and read raw data from `../data/`.
4. Add a row to the **Analyses** table above, and add any new data files to **Shared data**.
5. Put folder-specific ignore rules in a `.gitignore` inside the folder.

## Copyright

Card data comes from [Scryfall](https://scryfall.com/). Card art and text are © Wizards of the Coast and the individual artists. Downloaded card images are for coursework only and must not be committed or redistributed. Commit the download scripts instead.
