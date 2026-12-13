"""Avatar identifiers are portrait stems: AVTR-1's reference_frames plus the project's own
portraits/ (16:9 PNGs, shipped to /portraits). Voices are OpenAI Realtime voices."""

from pathlib import Path

ROOT = Path("/models")
PREVIEWS = ROOT / "previews"
CUSTOM = Path("/portraits")
BACKGROUND = "minimal_office"
DEFAULT = "lena"
VOICES = ("marin", "shimmer", "coral", "sage", "cedar", "ash", "ballad", "echo", "verse", "alloy")
# Keep the client allowlist, preview names and GPU registry in sync.
AVATARS = {
    "lena": "marin",
    "maria": "marin",
    "elena": "shimmer",
    "marcus": "cedar",
    "camila": "coral",
    "ben": "ash",
    "kate": "sage",
    "jack": "verse",
    "clara": "shimmer",
    "gordon": "ballad",
    "caroline": "marin",
    "john": "cedar",
    "may": "coral",
    "oliver": "echo",
    "olivia": "sage",
    "trevor": "ash",
    "ming": "shimmer",
    "arnold": "ballad",
    "mozart": "verse",
}
