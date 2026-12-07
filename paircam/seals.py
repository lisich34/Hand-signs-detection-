"""The seals the v3 detector knows, in the model's class order."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

# Index in this tuple == class index in the network output.  ``None`` marks
# outputs that are not a seal (the model's "unknown sign" class and a spare one).
MODEL_CLASSES: Tuple[Optional[str], ...] = (
    "rat",
    "ox",
    "tiger",
    "hare",
    "dragon",
    "serpent",
    "horse",
    "ram",
    "monkey",
    "bird",
    "dog",
    "boar",
    "clap",
    None,
    "mizunoe",
    None,
)

SEALS: Tuple[str, ...] = tuple(name for name in MODEL_CLASSES if name is not None)

JAPANESE: Dict[str, str] = {
    "rat": "Ne",
    "ox": "Ushi",
    "tiger": "Tora",
    "hare": "U",
    "dragon": "Tatsu",
    "serpent": "Mi",
    "horse": "Uma",
    "ram": "Hitsuji",
    "monkey": "Saru",
    "bird": "Tori",
    "dog": "Inu",
    "boar": "I",
    "clap": "Gassho",
    "mizunoe": "Mizunoe",
}
