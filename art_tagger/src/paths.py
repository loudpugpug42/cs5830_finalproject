"""Filesystem locations used by every script in this analysis.

The repository holds several analyses of Magic: The Gathering cards. The raw
Scryfall bulk files are shared and live in <repo>/data/; everything this
analysis produces stays inside <repo>/art_tagger/.
"""

from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent  # <repo>/art_tagger
REPO = PROJECT.parent                             # repository root

RAW_DATA = REPO / "data"         # shared raw Scryfall bulk files (git-ignored)
OUTPUTS = PROJECT / "outputs"    # label tables, splits, metrics, figures
IMAGES = PROJECT / "images"      # downloaded, resized art crops (git-ignored)


def find_raw(pattern: str) -> Path:
    """Newest file in the shared data folder matching a glob pattern."""
    matches = sorted(RAW_DATA.glob(pattern))
    if not matches:
        raise FileNotFoundError(f"No file matching {RAW_DATA / pattern}. See the repository README.")
    return matches[-1]
