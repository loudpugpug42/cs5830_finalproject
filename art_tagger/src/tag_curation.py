"""Hand-curated rules for which Scryfall tags are NOT used as training labels.

Edit these lists and re-run `python -m src.build_labels`. Every tag's
exclusion reason is written to outputs/tag_stats.csv so decisions are auditable.

Guiding question for each tag: "Could a careful person who knows nothing about
Magic lore assign this tag from the image alone?" If not, exclude it.
"""

# Exclude a tag AND all of its descendants. Keys are tag labels.
EXCLUDE_SUBTREES = {
    # Named characters: fine-grained identity recognition with few images each.
    "character": "named character",
    "real life historical figure": "named person",
    # Lore / setting: depends on knowledge outside the image.
    "plane": "lore/setting",
    "planar origin": "lore/setting",
    "external ip": "lore/setting",
    "un-iverse": "lore/setting",
    "real life location": "lore/setting",
    "faction symbol": "lore/setting",
    "school": "lore/setting",  # in-world institutions (Strixhaven, Tolarian Academy, ...)
    "bloomburrow animalfolk": "lore/setting",
    # Membership in a named group/franchise; children are mostly named characters.
    "superhero": "lore/group membership",
    "supervillain": "lore/group membership",
    "mutant": "lore/group membership",
    "ravnica guild": "lore/group membership",
    "tarkir clan": "lore/group membership",
    "arcavios college": "lore/group membership",
    "new capenna family": "lore/group membership",
    "gatewatch": "lore/group membership",
    "weatherlight crew": "lore/group membership",
    # Identity/demographic labels: not reliably determinable from appearance,
    # and ethically fraught to auto-predict. Mostly inherited from named characters.
    "person of color": "identity/demographic",
    "asian": "identity/demographic",
    "lgbtq-plus": "identity/demographic",
}

# Exclude only the listed tag (its children may still be used).
EXCLUDE_TAGS = {
    # Category containers: "has any child tag", not a visual concept.
    "art media": "category container",
    "pose": "category container",
    "location": "category container",
    "perspective": "category container",
    # Card metadata / community labels, not image content.
    "digital only artwork": "metadata",
    "panorama": "metadata",
    "meme": "metadata",
    "common target": "metadata",
    "ghirapur grand prix": "lore/setting",
    "the edge": "lore/setting",
    "symbol": "lore/setting (~95% are faction symbols)",
}

# A parent tag whose set of artworks overlaps one child's set at least this
# much (Jaccard similarity) is dropped as a near-duplicate of that child.
NEAR_DUPLICATE_JACCARD = 0.95

# ---------------------------------------------------------------------------
# Horizontal-flip augmentation (used by src/dataset.py, not by build_labels).
# Flipping an image left-right changes the truth of some tags.

# Pairs whose labels are swapped when an image is flipped.
FLIP_SWAP = [
    ("left-facing", "right-facing"),
]

# Tags whose label becomes unknown after a flip, because the mirrored concept
# has no tag in the vocabulary (a flipped left-handed figure is right-handed,
# and a flipped right-handed one looks left-handed but is not tagged). On
# flipped images these tags are masked out of the loss. A FLIP_SWAP tag whose
# partner is not in the vocabulary is treated the same way.
FLIP_IGNORE = [
    "left-handed",
]

# ---------------------------------------------------------------------------
# Reporting categories (used by src/evaluate.py to group per-tag results).
# A tag gets the first category whose list contains the tag itself or one of
# its top-level ancestors in the tag hierarchy; anything else is "object & detail".

TAG_CATEGORIES = {
    "count": ["solo", "duo", "two figures", "three figures", "four figures", "group", "crowd", "army", "no one"],
    "media & style": ["art media", "monochromatic", "anime", "creation date", "signature", "word-art-title",
                      "horror", "cute", "symmetry", "bisexual lighting", "backlit"],
    "composition": ["pose", "perspective", "for scale", "eye contact", "face obscured", "neutral background",
                    "abstract background", "blue background", "green background", "yellow background",
                    "red background", "gray background", "orange background", "purple background", "reflection"],
    "setting": ["outdoor", "indoor", "sky", "cloud", "water", "forest", "mountain", "desert", "swamp", "plains",
                "cave", "cityscape", "space", "day", "night", "snow", "mist", "sun", "moon", "stars", "horizon",
                "cliff", "path", "ruin", "building", "bridge", "stair", "wall", "window", "column", "archway",
                "dark", "light ray", "sand", "ice", "wave", "stone", "plant", "fungus"],
    "creature & figure": ["humanoid", "animal", "anthropomorphic", "aquatic creature", "undead", "spirit", "dragon",
                          "elemental", "demon", "vampire", "werewolf", "eldrazi", "phyrexian", "robot", "construct",
                          "alien", "faerie", "wing", "hybrid", "mystical creature", "knight", "soldier", "wizard",
                          "pirate", "child", "elderly", "male", "female", "hooded figure", "little guy",
                          "mount & rider", "corpse"],
}
DEFAULT_CATEGORY = "object & detail"
