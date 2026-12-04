#!/usr/bin/env python3
"""Find similar Chinese characters with a layered CV/semantic design.

Pipeline model:
1) CV layer
     - `--method glyph` or `--method ssim` (mutually exclusive direct method)
2) Semantic layer (optional append)
     - `--include-phonetic`
     - `--include-decomposition`
     - Can enable none, one, or both include flags
    - In `exp`, include flags still append semantic pairs regardless of CV pass
3) Experimental mode
     - `--method exp` always computes both glyph and ssim scores
     - `--use-phonetic`: metadata only (tags candidates, never adds/removes them)
     - `--use-decomposition`: a decomposition relation is itself a pass condition,
       so this flag DOES add candidates (and tags them)

Decomposition matching rule:
1) character exists in both character_info.json and dictionary.json, AND
2) for decomposition length >= 4: decompositions have equal length and differ at exactly one position, AND
3) for decomposition length == 3:
    - structure operator does not need to match
     - if both characters share the same radical at the same IDS component position,
          compare the other component with Rule 1 glyph threshold
     - if both characters share the same non-radical component at the same IDS
          component position, compare whole-character glyph similarity with Rule 2 threshold
    - separate rule ("contains component"): if a character's non-radical component
      is itself in character_info.json, include that (character, component) pair
      when the component makes up at least CONTAINS_MIN_STROKE_RATIO of the character's
      strokes and the pair passes DECOMPOSITION_THRESHOLDS[2]

Phonetic matching rule:
1) query phonetic == candidate character, OR
2) candidate phonetic == query character, OR
3) query and candidate share the same phonetic.

Examples:
    python3 scrap/find_similar_characters.py --method glyph --threshold 0.90 --include-phonetic
    python3 scrap/find_similar_characters.py --method ssim --threshold 0.60 --include-decomposition
    python3 scrap/find_similar_characters.py --method exp --glyph-threshold 0.60 --ssim-threshold 0.95 --use-phonetic --use-decomposition --max-stroke-gap 4

Current:
    python3 scrap/find_similar_characters.py --method exp --use-decomposition --max-stroke-gap 4
    (exp-mode thresholds are the constants below, not CLI flags)

Current settings (exp mode, PingFang SC font)
---------------------------------------------
Pre-filter: stroke-count difference <= 4 (--max-stroke-gap).

A pair is kept if ANY rule below passes.

Visual rules (glyph = MobileNetV3 cosine, ssim = SSIM, both 0-1):
    R1  ssim + glyph >= 1.485                     EXP_SCORE_SUM_MIN
    R2  glyph >= 0.96  and ssim >= 0.24           EXP_HIGH_GLYPH_MIN / EXP_HIGH_GLYPH_SSIM_MIN
        (same shape, strokes shifted: 主/玉, 未/术)
    R3  glyph >= 0.955 and ssim >= 0.485          EXP_MID_GLYPH_MIN / EXP_MID_GLYPH_SSIM_MIN

Decomposition rules (IDS from dictionary.json; on with --use-decomposition):
    D0  decomposition length >= 4: same length, differs in exactly one symbol (no score)
    D1  same radical in the same position; other components glyph >= 0.94
                                                  DECOMPOSITION_THRESHOLDS[0]
    D2  same non-radical component in the same position; whole-character glyph >= 0.91
                                                  DECOMPOSITION_THRESHOLDS[1]
    D3  "contains component": a character's non-radical component is itself an HSK
        character (妈->马), glyph >= 0.0 and strokes(component)/strokes(character) >= 0.5
                                                  DECOMPOSITION_THRESHOLDS[2] / CONTAINS_MIN_STROKE_RATIO

Outputs: public/character_info.json (slim: character + pinyins per similar character)
and scrap/character_info_full.json (all scores and rule tags, for checking).
Result with these settings: 6726 directed links (3363 pairs).
"""

from __future__ import annotations

import argparse
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

import torch
from PIL import Image, ImageDraw, ImageFont
from torchvision.models import MobileNet_V3_Small_Weights, mobilenet_v3_small

try:
    from skimage.metrics import structural_similarity as skimage_ssim
except Exception:
    skimage_ssim = None


REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CHARACTER_INFO_PATH = REPO_ROOT / "public" / "character_info.json"
DEFAULT_DICTIONARY_PATH = REPO_ROOT / "scrap" / "dictionary.json"
DEFAULT_SSIM_CACHE = REPO_ROOT / "scrap" / "ssim_cache.npz"
# Full output (all scores / rule tags) for local checking; public/ gets a slim copy.
DEFAULT_FULL_OUTPUT_PATH = REPO_ROOT / "scrap" / "character_info_full.json"
# The only fields the app reads from a similar-character entry.
SLIM_ENTRY_FIELDS = ("character", "pinyins")

# (font file, face index inside a .ttc collection). Face 0 of PingFang.ttc is
# PingFang HK (Hong Kong forms, missing e.g. 敌杂稳虑远迟); face 2 is PingFang SC,
# the mainland simplified forms that HSK learners actually see.
DEFAULT_FONT_CANDIDATES = (
    (Path("/System/Library/Fonts/PingFang.ttc"), 2),        # PingFang SC Regular
    (Path("/System/Library/Fonts/STHeiti Medium.ttc"), 1),  # Heiti SC Medium
)


@dataclass(frozen=True)
class FontSpec:
    path: Path
    index: int = 0

    def load(self, size: int) -> ImageFont.FreeTypeFont:
        return ImageFont.truetype(str(self.path), size=size, index=self.index)

    def __str__(self) -> str:
        # Also used as the SSIM cache key, so a face change invalidates the cache.
        return f"{self.path}#{self.index}"


CANVAS_SIZE = 64
# Quick in-file defaults.
glyph_method = "cosine"
include_phonetic_default = False
include_decomposition_default = False
use_phonetic_default = False
use_decomposition_default = False
decomposition_method = "decomposition"


def log(message: str) -> None:
    print(f"[find-similar-characters] {message}", flush=True)


def load_dictionary_records(path: Path) -> dict[str, dict[str, Any]]:
    raw = path.read_text(encoding="utf-8")
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError:
        records = [json.loads(line) for line in raw.splitlines() if line.strip()]
    else:
        records = parsed.get("characters", parsed) if isinstance(parsed, dict) else parsed
        if isinstance(records, dict):
            records = list(records.values())

    if not isinstance(records, list):
        raise ValueError(f"{path} does not contain a character record list.")

    return {
        record["character"]: record
        for record in records
        if isinstance(record, dict) and isinstance(record.get("character"), str) and len(record["character"]) == 1
    }


def build_stroke_counts(records: dict[str, dict[str, Any]]) -> dict[str, int]:
    return {
        character: len(record.get("matches", []))
        for character, record in records.items()
        if isinstance(record.get("matches"), list) and len(record["matches"]) > 0
    }


def pinyins_for(info: dict[str, Any]) -> list[str]:
    pinyins = [info.get("sample_pinyin", ""), *(info.get("other_pinyins", []) or [])]
    return [pinyin for pinyin in pinyins if pinyin]


def extract_phonetic(record: dict[str, Any]) -> str:
    etymology = record.get("etymology")
    if not isinstance(etymology, dict):
        return ""
    value = etymology.get("phonetic")
    if not isinstance(value, str):
        return ""
    return value.strip()


def build_phonetic_map(records: dict[str, dict[str, Any]], characters: list[str]) -> dict[str, str]:
    return {character: extract_phonetic(records.get(character, {})) for character in characters}


def build_decomposition_map(records: dict[str, dict[str, Any]], characters: list[str]) -> dict[str, str]:
    character_set = set(characters)
    out: dict[str, str] = {}
    for character, record in records.items():
        if character not in character_set:
            continue
        decomposition = record.get("decomposition")
        if isinstance(decomposition, str):
            decomposition = decomposition.strip()
            if len(decomposition) >= 3:
                out[character] = decomposition
    return out


def build_radical_map(records: dict[str, dict[str, Any]], characters: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for character in characters:
        record = records.get(character, {})
        radical = record.get("radical") if isinstance(record, dict) else ""
        out[character] = radical.strip() if isinstance(radical, str) else ""
    return out

# Thresholds for the 3 decomposition length==3 subrules (D1, D2, D3 in the module docstring).
DECOMPOSITION_THRESHOLDS = [
    0.94,   # [0] shared radical position -> compare the other components
    0.91,   # [1] shared non-radical position -> compare whole-character glyphs
    0.0,    # [2] direct (character, non-radical-component) pairing
]
CONTAINS_RELATION = "contains_component"
# "Contains component" pairs need the component to be a big part of the character:
# strokes(component) / strokes(character) >= this. 妈(6)->马(3) = 0.50 kept; 天(4)->一(1) = 0.25 dropped.
CONTAINS_MIN_STROKE_RATIO = 0.5

# Exp-mode visual rules (R1-R3 in the module docstring). A pair passes if any one holds;
# decomposition relations still pass on their own. These replace the old HK-font rules
# "ssim>=0.60 & glyph>=0.90", "ssim>=0.55 & glyph>=0.95" and "glyph>=0.961", so
# --ssim-threshold / --glyph-threshold are no longer used in exp mode.
# R1: ssim + glyph >= EXP_SCORE_SUM_MIN.
EXP_SCORE_SUM_MIN = 1.485
# R2: same overall shape but strokes shifted (low SSIM), e.g. 主/玉, 未/术.
EXP_HIGH_GLYPH_MIN = 0.96
EXP_HIGH_GLYPH_SSIM_MIN = 0.24
# R3: very similar glyph with decent SSIM.
EXP_MID_GLYPH_MIN = 0.955
EXP_MID_GLYPH_SSIM_MIN = 0.485
decomposition_placeholder_components = {"？", "?"}


@dataclass(frozen=True)
class RunConfig:
    # Selection and method.
    method: str
    only_character: Optional[str]

    # Score cutoffs.
    threshold: Optional[float]
    glyph_threshold: Optional[float]
    ssim_threshold: Optional[float]

    # Structural filter.
    max_stroke_gap: int

    # Semantic options.
    use_phonetic: bool
    use_decomposition: bool
    include_phonetic: bool
    include_decomposition: bool

    # Glyph rendering/embedding settings.
    glyph_metric: str
    glyph_font: Optional[str]
    glyph_font_index: Optional[int]
    glyph_device: str

    # SSIM cache settings.
    ssim_size: int
    ssim_cache_path: Path
    refresh_ssim_cache: bool


@dataclass(frozen=True)
class MatchContext:
    characters: list[str]
    character_info: dict[str, dict[str, Any]]
    stroke_counts: dict[str, int]
    phonetic_map: dict[str, str]
    max_stroke_gap: int


@dataclass(frozen=True)
class GlyphLookup:
    index_by_symbol: dict[str, int]
    similarities_by_symbol: torch.Tensor


@dataclass(frozen=True)
class SsimLookup:
    index_by_character: dict[str, int]
    scores: Any


@dataclass(frozen=True)
class DecompositionLookup:
    decomposition_map: dict[str, str]
    radical_map: dict[str, str]
    character_set: set[str]
    glyph_lookup: GlyphLookup
    stroke_counts: dict[str, int]


def non_radical_component_for_len3(left_component: str, right_component: str, radical: str) -> Optional[str]:
    """Return the non-radical component from a len-3 decomposition when identifiable."""
    if not radical:
        return None
    if left_component == radical and right_component != radical:
        return right_component
    if right_component == radical and left_component != radical:
        return left_component
    return None


def is_valid_decomposition_component(component: str) -> bool:
    if not component or component.isspace():
        return False
    return component not in decomposition_placeholder_components


def parse_len3_decomposition(decomposition: str) -> Optional[tuple[str, str, str]]:
    if len(decomposition) != 3:
        return None
    return decomposition[0], decomposition[1], decomposition[2]


def collect_len3_decomposition_components(decomposition_map: dict[str, str]) -> set[str]:
    components: set[str] = set()
    for decomposition in decomposition_map.values():
        parsed = parse_len3_decomposition(decomposition)
        if parsed is None:
            continue
        _, left_component, right_component = parsed
        if is_valid_decomposition_component(left_component):
            components.add(left_component)
        if is_valid_decomposition_component(right_component):
            components.add(right_component)
    return components


def glyph_similarity_for_symbols(
    left: str,
    right: str,
    glyph_index_by_symbol: dict[str, int],
    glyph_similarities_by_symbol: torch.Tensor,
) -> Optional[float]:
    if left == right:
        return 1.0
    left_index = glyph_index_by_symbol.get(left)
    right_index = glyph_index_by_symbol.get(right)
    if left_index is None or right_index is None:
        return None
    return float(glyph_similarities_by_symbol[left_index, right_index].item())


def decomposition_is_single_change(left: str, right: str) -> bool:
    if len(left) != len(right):
        return False
    return sum(a != b for a, b in zip(left, right)) == 1


def match_direct_component_pair(
    query: str,
    candidate: str,
    *,
    left_component: str,
    right_component: str,
    radical: str,
    character_set: set[str],
    glyph_index_by_symbol: dict[str, int],
    glyph_similarities_by_symbol: torch.Tensor,
    glyph_threshold: float,
    stroke_counts: dict[str, int],
) -> tuple[bool, Optional[float], bool]:
    query_non_radical_component = non_radical_component_for_len3(
        left_component=left_component,
        right_component=right_component,
        radical=radical,
    )

    if not query_non_radical_component:
        return False, None, False
    if not is_valid_decomposition_component(query_non_radical_component):
        return False, None, False
    if query_non_radical_component not in character_set:
        return False, None, False
    if candidate != query_non_radical_component:
        return False, None, False
    query_strokes = stroke_counts.get(query)
    component_strokes = stroke_counts.get(query_non_radical_component)
    if not query_strokes or not component_strokes:
        return False, None, False
    if component_strokes / query_strokes < CONTAINS_MIN_STROKE_RATIO:
        return False, None, False

    pair_score = glyph_similarity_for_symbols(
        query,
        query_non_radical_component,
        glyph_index_by_symbol,
        glyph_similarities_by_symbol,
    )
    if pair_score is None or pair_score < glyph_threshold:
        return False, pair_score, False
    return True, pair_score, True


def decomposition_match_details(
    query: str,
    candidate: str,
    decomposition_lookup: DecompositionLookup,
    thresholds: Optional[list[float]] = None,
) -> tuple[bool, Optional[float], Optional[str], bool]:
    # Returns: (matched, optional_glyph_score, rule_tag, direct_component_flag)
    decomposition_map = decomposition_lookup.decomposition_map
    radical_map = decomposition_lookup.radical_map
    active_thresholds = thresholds if thresholds is not None else DECOMPOSITION_THRESHOLDS
    shared_radical_component_threshold = active_thresholds[0]
    shared_non_radical_whole_threshold = active_thresholds[1]
    direct_component_pair_threshold = active_thresholds[2]

    query_decomp = decomposition_map.get(query)
    candidate_decomp = decomposition_map.get(candidate)
    if not query_decomp or not candidate_decomp:
        return False, None, None, False

    if len(query_decomp) >= 4 and len(query_decomp) == len(candidate_decomp):
        is_match = decomposition_is_single_change(query_decomp, candidate_decomp)
        return is_match, None, ("length_ge_4_single_change" if is_match else None), False

    query_parts = parse_len3_decomposition(query_decomp)
    candidate_parts = parse_len3_decomposition(candidate_decomp)
    if query_parts is None or candidate_parts is None:
        return False, None, None, False

    _, query_left_component, query_right_component = query_parts
    _, candidate_left_component, candidate_right_component = candidate_parts

    query_component_pair = (query_left_component, query_right_component)
    candidate_component_pair = (candidate_left_component, candidate_right_component)
    query_radical = radical_map.get(query, "")
    candidate_radical = radical_map.get(candidate, "")

    # Rule 3 (separate idea): directly pair the query character with its
    # non-radical component when that component is also a character in
    # character_info.json, and the pair passes Rule 3 glyph threshold.
    is_direct_pair, direct_pair_score, component_in_character_info = match_direct_component_pair(
        query=query,
        candidate=candidate,
        left_component=query_left_component,
        right_component=query_right_component,
        radical=query_radical,
        character_set=decomposition_lookup.character_set,
        glyph_index_by_symbol=decomposition_lookup.glyph_lookup.index_by_symbol,
        glyph_similarities_by_symbol=decomposition_lookup.glyph_lookup.similarities_by_symbol,
        glyph_threshold=direct_component_pair_threshold,
        stroke_counts=decomposition_lookup.stroke_counts,
    )
    if is_direct_pair:
        return True, direct_pair_score, "length_3_direct_component_pair", component_in_character_info

    # Rule 1: same radical at the same IDS component position, then compare
    # glyph similarity on the remaining component using rule1_glyph_threshold.
    if query_radical and candidate_radical and query_radical == candidate_radical:
        for position in (0, 1):
            if query_component_pair[position] != query_radical:
                continue
            if candidate_component_pair[position] != candidate_radical:
                continue

            other_position = 1 - position
            query_other_component = query_component_pair[other_position]
            candidate_other_component = candidate_component_pair[other_position]
            if not is_valid_decomposition_component(query_other_component):
                continue
            if not is_valid_decomposition_component(candidate_other_component):
                continue
            if query_other_component == candidate_other_component:
                continue

            component_score = glyph_similarity_for_symbols(
                query_other_component,
                candidate_other_component,
                decomposition_lookup.glyph_lookup.index_by_symbol,
                decomposition_lookup.glyph_lookup.similarities_by_symbol,
            )
            if component_score is not None and component_score >= shared_radical_component_threshold:
                return True, component_score, "length_3_rule_1_component", False

    # Rule 2: same non-radical component at the same IDS component position,
    # then compare glyph similarity on the whole character using
    # rule2_glyph_threshold.
    for position in (0, 1):
        shared_component = query_component_pair[position]
        if not is_valid_decomposition_component(shared_component):
            continue
        if shared_component != candidate_component_pair[position]:
            continue
        if shared_component == query_radical or shared_component == candidate_radical:
            continue

        whole_score = glyph_similarity_for_symbols(
            query,
            candidate,
            decomposition_lookup.glyph_lookup.index_by_symbol,
            decomposition_lookup.glyph_lookup.similarities_by_symbol,
        )
        if whole_score is not None and whole_score >= shared_non_radical_whole_threshold:
            return True, whole_score, "length_3_rule_2_whole", False

    return False, None, None, False


def phonetic_match_details(query: str, candidate: str, phonetic_map: dict[str, str]) -> tuple[bool, bool, bool, bool]:
    """Return phonetic relation booleans.

    Returns:
      (is_match, query_phonetic_is_candidate, candidate_phonetic_is_query, shared_phonetic)
    """

    query_phonetic = phonetic_map.get(query, "")
    candidate_phonetic = phonetic_map.get(candidate, "")

    query_phonetic_is_candidate = bool(query_phonetic) and query_phonetic == candidate
    candidate_phonetic_is_query = bool(candidate_phonetic) and candidate_phonetic == query
    shared_phonetic = bool(query_phonetic) and query_phonetic == candidate_phonetic

    is_match = query_phonetic_is_candidate or candidate_phonetic_is_query or shared_phonetic
    return is_match, query_phonetic_is_candidate, candidate_phonetic_is_query, shared_phonetic


def resolve_font_path(requested_path: Optional[str], requested_index: Optional[int] = None) -> FontSpec:
    if requested_path:
        path = Path(requested_path).expanduser()
        if path.is_file():
            return FontSpec(path, requested_index or 0)
        raise FileNotFoundError(f"Font not found: {path}")

    for path, index in DEFAULT_FONT_CANDIDATES:
        if path.is_file():
            return FontSpec(path, index if requested_index is None else requested_index)
    raise FileNotFoundError("No supported Chinese font was found. Pass one with --glyph-font.")


def renders_blank(symbol: str, font_path: FontSpec) -> bool:
    """True when the font has no glyph for symbol (it would render as an empty image)."""
    import numpy as np

    return not (np.asarray(render_character(symbol, font_path)) < 128).any()


def resolve_torch_device(device_name: str) -> torch.device:
    if device_name == "mps":
        return torch.device("mps")
    if device_name == "cpu":
        return torch.device("cpu")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def render_character(character: str, font_path: FontSpec) -> Image.Image:
    canvas = Image.new("L", (CANVAS_SIZE, CANVAS_SIZE), color=255)
    draw = ImageDraw.Draw(canvas)
    font = font_path.load(56)
    left, top, right, bottom = draw.textbbox((0, 0), character, font=font)
    width = right - left
    height = bottom - top
    draw.text(((CANVAS_SIZE - width) / 2 - left, (CANVAS_SIZE - height) / 2 - top), character, fill=0, font=font)
    return canvas


def render_character_array(character: str, font_path: FontSpec, size: int = CANVAS_SIZE) -> Any:
    import numpy as np

    canvas = Image.new("L", (size, size), color=255)
    draw = ImageDraw.Draw(canvas)
    font = font_path.load(int(size * 0.85))
    left, top, right, bottom = draw.textbbox((0, 0), character, font=font)
    width = right - left
    height = bottom - top
    draw.text(((size - width) / 2 - left, (size - height) / 2 - top), character, fill=0, font=font)
    return np.asarray(canvas, dtype=np.uint8)


def ssim_score(image_one: Any, image_two: Any) -> float:
    import numpy as np

    if skimage_ssim is not None:
        score, _ = skimage_ssim(image_one, image_two, full=True)
        return float(score)

    diff = np.mean(np.abs(image_one.astype(np.float32) - image_two.astype(np.float32))) / 255.0
    return float(1.0 - 2.0 * diff)


def load_ssim_cache(cache_path: Path, characters: list[str], font_path: FontSpec, ssim_size: int) -> Optional[tuple[Any, dict[str, int]]]:
    import numpy as np

    if not cache_path.exists():
        return None

    try:
        archive = np.load(cache_path, allow_pickle=False)
    except Exception:
        return None

    try:
        cached_characters = [str(item) for item in archive["characters"].tolist()]
        cached_scores = archive["scores"]
        cached_size = int(archive["ssim_size"].item())
        cached_font = str(archive["font_path"].item())
    except Exception:
        return None

    expected = list(characters)
    if cached_characters != expected:
        return None
    if cached_scores.shape != (len(expected), len(expected)):
        return None
    if cached_size != ssim_size:
        return None
    if cached_font != str(font_path):
        return None

    index_by_character = {character: index for index, character in enumerate(expected)}
    return cached_scores, index_by_character


def build_and_save_ssim_cache(cache_path: Path, characters: list[str], font_path: FontSpec, ssim_size: int) -> tuple[Any, dict[str, int]]:
    import numpy as np

    total = len(characters)
    images = {character: render_character_array(character, font_path, size=ssim_size) for character in characters}
    scores = np.empty((total, total), dtype=np.float32)

    started = time.time()
    for left_index, left_character in enumerate(characters):
        left_image = images[left_character]
        scores[left_index, left_index] = 1.0

        for right_index in range(left_index + 1, total):
            right_character = characters[right_index]
            score = ssim_score(left_image, images[right_character])
            scores[left_index, right_index] = score
            scores[right_index, left_index] = score

        if (left_index + 1) % 25 == 0 or left_index + 1 == total:
            elapsed = time.time() - started
            rate = (left_index + 1) / elapsed if elapsed > 0 else 0.0
            eta_seconds = (total - (left_index + 1)) / rate if rate > 0 else 0.0
            log(f"SSIM cache build {left_index + 1}/{total} rows | elapsed={elapsed:.1f}s | eta={eta_seconds:.1f}s")

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        cache_path,
        scores=scores,
        characters=np.asarray(characters),
        ssim_size=np.asarray([ssim_size], dtype=np.int32),
        font_path=np.asarray([str(font_path)]),
    )
    index_by_character = {character: index for index, character in enumerate(characters)}
    return scores, index_by_character


def load_or_build_ssim_cache(
    cache_path: Path,
    refresh: bool,
    characters: list[str],
    font_path: FontSpec,
    ssim_size: int,
) -> tuple[Any, dict[str, int]]:
    if not refresh:
        cached = load_ssim_cache(cache_path, characters, font_path, ssim_size)
        if cached is not None:
            log(f"SSIM cache: loaded {cache_path}")
            return cached

    reason = "refresh requested" if refresh else "missing or incompatible"
    log(f"SSIM cache: building ({reason})")
    matrix, index_by_character = build_and_save_ssim_cache(cache_path, characters, font_path, ssim_size)
    log(f"SSIM cache: saved {cache_path}")
    return matrix, index_by_character


def build_embeddings(characters: list[str], font_path: FontSpec, device: torch.device) -> torch.Tensor:
    weights = MobileNet_V3_Small_Weights.DEFAULT
    preprocess = weights.transforms()
    model = mobilenet_v3_small(weights=weights).features.to(device).eval()
    images = torch.stack([preprocess(render_character(character, font_path).convert("RGB")) for character in characters])

    batches = []
    batch_size = 64
    total_batches = (len(images) + batch_size - 1) // batch_size
    with torch.inference_mode():
        for batch_index, start in enumerate(range(0, len(images), batch_size), start=1):
            features = model(images[start : start + batch_size].to(device))
            pooled = features.mean(dim=(2, 3))
            batches.append(torch.nn.functional.normalize(pooled, dim=1).cpu())
            if batch_index % 8 == 0 or batch_index == total_batches:
                log(f"Glyph embedding progress: batch {batch_index}/{total_batches}")
    return torch.cat(batches)


def similarity_matrix(embeddings: torch.Tensor, metric: str) -> torch.Tensor:
    cosine = embeddings @ embeddings.T
    if metric == "cosine":
        return cosine
    if metric == "euclidean":
        return 1 - torch.cdist(embeddings, embeddings) / 2
    if metric == "tanh":
        return (torch.tanh(2 * cosine) + 1) / 2
    raise ValueError(f"Unsupported metric: {metric}")


def normalize_glyph_metric(metric: str) -> str:
    normalized = (metric or "").strip().lower()
    if normalized == "euclidian":
        return "euclidean"
    if normalized in ("cosine", "euclidean", "tanh"):
        return normalized
    raise ValueError(f"Unsupported metric: {metric}")


def rank_glyph(
    query: str,
    context: MatchContext,
    glyph_lookup: GlyphLookup,
    threshold: float,
    use_phonetic: bool,
) -> list[dict[str, Any]]:
    # Quick skip when stroke metadata is unavailable for the query.
    query_strokes = context.stroke_counts.get(query)
    if query_strokes is None:
        return []

    results: list[tuple[str, float, int, bool]] = []
    for candidate in context.characters:
        if candidate == query:
            continue
        score = glyph_similarity_for_symbols(
            query,
            candidate,
            glyph_lookup.index_by_symbol,
            glyph_lookup.similarities_by_symbol,
        )
        if score is None:
            continue

        candidate_strokes = context.stroke_counts.get(candidate)
        if candidate_strokes is None:
            continue
        stroke_gap = abs(query_strokes - candidate_strokes)
        if stroke_gap > context.max_stroke_gap:
            continue

        phonetic_match = use_phonetic and phonetic_match_details(query, candidate, context.phonetic_map)[0]
        if score < threshold:
            continue

        results.append((candidate, score, stroke_gap, phonetic_match))

    results.sort(key=lambda item: (-item[1], item[0]))
    output = []
    for candidate, score, stroke_gap, phonetic_match in results:
        entry: dict[str, Any] = {
            "character": candidate,
            "pinyins": pinyins_for(context.character_info[candidate]),
            "score": round(score, 4),
            "glyph_score": round(score, 4),
            "stroke_count_difference": stroke_gap,
        }
        if phonetic_match:
            entry["phonetic_match"] = True
        output.append(entry)
    return output


def rank_ssim(
    query: str,
    context: MatchContext,
    ssim_lookup: SsimLookup,
    threshold: float,
    use_phonetic: bool,
) -> list[dict[str, Any]]:
    # Quick skip when stroke metadata or SSIM index is unavailable.
    query_index = ssim_lookup.index_by_character.get(query)
    query_strokes = context.stroke_counts.get(query)
    if query_index is None or query_strokes is None:
        return []

    results: list[tuple[str, float, int, bool]] = []
    for candidate in context.characters:
        if candidate == query:
            continue
        candidate_index = ssim_lookup.index_by_character.get(candidate)
        candidate_strokes = context.stroke_counts.get(candidate)
        if candidate_index is None or candidate_strokes is None:
            continue

        stroke_gap = abs(query_strokes - candidate_strokes)
        if stroke_gap > context.max_stroke_gap:
            continue

        score = float(ssim_lookup.scores[query_index, candidate_index])
        phonetic_match = use_phonetic and phonetic_match_details(query, candidate, context.phonetic_map)[0]

        if score < threshold:
            continue

        results.append((candidate, score, stroke_gap, phonetic_match))

    results.sort(key=lambda item: (-item[1], item[0]))
    output = []
    for candidate, score, stroke_gap, phonetic_match in results:
        entry: dict[str, Any] = {
            "character": candidate,
            "pinyins": pinyins_for(context.character_info[candidate]),
            "score": round(score, 4),
            "ssim_score": round(score, 4),
            "stroke_count_difference": stroke_gap,
        }
        if phonetic_match:
            entry["phonetic_match"] = True
        output.append(entry)
    return output


def rank_exp(
    query: str,
    context: MatchContext,
    ssim_lookup: SsimLookup,
    decomposition_lookup: DecompositionLookup,
    glyph_threshold: Optional[float],
    ssim_threshold: Optional[float],
    use_phonetic: bool,
    use_decomposition: bool,
) -> list[dict[str, Any]]:
    # Experimental mode fuses SSIM, glyph, and optional semantic relations.
    query_ssim_index = ssim_lookup.index_by_character.get(query)
    query_strokes = context.stroke_counts.get(query)
    if query_ssim_index is None or query_strokes is None:
        return []

    results: list[tuple[str, float, float, int, bool, bool, Optional[float], bool]] = []
    for candidate in context.characters:
        if candidate == query:
            continue

        candidate_ssim_index = ssim_lookup.index_by_character.get(candidate)
        candidate_strokes = context.stroke_counts.get(candidate)
        if candidate_ssim_index is None or candidate_strokes is None:
            continue

        stroke_gap = abs(query_strokes - candidate_strokes)
        if stroke_gap > context.max_stroke_gap:
            continue

        glyph_score_raw = glyph_similarity_for_symbols(
            query,
            candidate,
            decomposition_lookup.glyph_lookup.index_by_symbol,
            decomposition_lookup.glyph_lookup.similarities_by_symbol,
        )
        if glyph_score_raw is None:
            continue
        glyph_score = float(glyph_score_raw)
        ssim_score_value = float(ssim_lookup.scores[query_ssim_index, candidate_ssim_index])

        phonetic_relation = None
        if use_phonetic:
            phonetic_relation = phonetic_match_details(query, candidate, context.phonetic_map)[0]

        decomposition_relation = None
        decomposition_relation_score: Optional[float] = None
        decomposition_component_in_character_info = False
        if use_decomposition:
            decomposition_relation, decomposition_relation_score, _, decomposition_component_in_character_info = decomposition_match_details(
                query,
                candidate,
                decomposition_lookup,
            )

        pass_condition = (
            (ssim_score_value + glyph_score >= EXP_SCORE_SUM_MIN)
            or (glyph_score >= EXP_HIGH_GLYPH_MIN and ssim_score_value >= EXP_HIGH_GLYPH_SSIM_MIN)
            or (glyph_score >= EXP_MID_GLYPH_MIN and ssim_score_value >= EXP_MID_GLYPH_SSIM_MIN)
            or decomposition_relation
        )

        if not pass_condition:
            continue

        results.append(
            (
                candidate,
                glyph_score,
                ssim_score_value,
                stroke_gap,
                use_phonetic and phonetic_relation,
                use_decomposition and decomposition_relation,
                decomposition_relation_score,
                decomposition_component_in_character_info,
            )
        )

    results.sort(key=lambda item: (-item[2], -item[1], item[0]))
    output = []
    for candidate, glyph_score, ssim_score_value, stroke_gap, phonetic_hit, decomposition_hit, decomposition_score, component_in_character_info in results:
        entry: dict[str, Any] = {
            "character": candidate,
            "pinyins": pinyins_for(context.character_info[candidate]),
            "glyph_score": round(glyph_score, 4),
            "ssim_score": round(ssim_score_value, 4),
            "stroke_count_difference": stroke_gap,
        }
        if phonetic_hit:
            entry["phonetic_relation"] = True
        if decomposition_hit:
            entry["decomposition_relation"] = True
            if decomposition_score is not None:
                entry["decomposition_glyph_score"] = round(decomposition_score, 4)
            if component_in_character_info:
                entry["decomposition_component_in_character_info"] = True
                entry["relation"] = CONTAINS_RELATION
        output.append(entry)

    return output


def append_phonetic_entries(
    query: str,
    matches: list[dict[str, Any]],
    characters: list[str],
    char_info: dict[str, dict[str, Any]],
    phonetic_map: dict[str, str],
) -> list[dict[str, Any]]:
    existing = {
        entry.get("character")
        for entry in matches
        if isinstance(entry, dict) and isinstance(entry.get("character"), str)
    }

    extras = []
    for candidate in characters:
        if candidate == query or candidate in existing:
            continue
        if not phonetic_match_details(query, candidate, phonetic_map)[0]:
            continue
        extras.append(
            {
                "character": candidate,
                "pinyins": pinyins_for(char_info[candidate]),
                "method": "phonetic",
            }
        )

    extras.sort(key=lambda item: item["character"])
    return matches + extras


def append_decomposition_entries(
    query: str,
    matches: list[dict[str, Any]],
    characters: list[str],
    char_info: dict[str, dict[str, Any]],
    decomposition_lookup: DecompositionLookup,
) -> list[dict[str, Any]]:
    existing = {
        entry.get("character")
        for entry in matches
        if isinstance(entry, dict) and isinstance(entry.get("character"), str)
    }

    extras = []
    for candidate in characters:
        if candidate == query or candidate in existing:
            continue
        is_match, decomposition_score, _, component_in_character_info = decomposition_match_details(
            query,
            candidate,
            decomposition_lookup,
        )
        if not is_match:
            continue
        entry: dict[str, Any] = {
            "character": candidate,
            "pinyins": pinyins_for(char_info[candidate]),
            "method": decomposition_method,
        }
        if decomposition_score is not None:
            entry["decomposition_glyph_score"] = round(decomposition_score, 4)
        if component_in_character_info:
            entry["decomposition_component_in_character_info"] = True
            entry["relation"] = CONTAINS_RELATION
        extras.append(entry)

    extras.sort(key=lambda item: item["character"])
    return matches + extras


def apply_symmetric_direct_component_pairs(
    character_info: dict[str, dict[str, Any]],
    decomposition_lookup: DecompositionLookup,
    direct_component_pair_threshold: float = DECOMPOSITION_THRESHOLDS[2],
    only_characters: Optional[set[str]] = None,
) -> int:
    added_directed_edges = 0
    decomposition_map = decomposition_lookup.decomposition_map
    radical_map = decomposition_lookup.radical_map

    for query in sorted(decomposition_lookup.character_set):
        query_decomp = decomposition_map.get(query)
        query_len3 = parse_len3_decomposition(query_decomp or "")
        if query_len3 is None:
            continue

        _, query_left_component, query_right_component = query_len3
        query_radical = radical_map.get(query, "")

        candidate = non_radical_component_for_len3(
            left_component=query_left_component,
            right_component=query_right_component,
            radical=query_radical,
        ) or ""
        if not candidate:
            continue

        is_match, pair_score, _ = match_direct_component_pair(
            query=query,
            candidate=candidate,
            left_component=query_left_component,
            right_component=query_right_component,
            radical=query_radical,
            character_set=decomposition_lookup.character_set,
            glyph_index_by_symbol=decomposition_lookup.glyph_lookup.index_by_symbol,
            glyph_similarities_by_symbol=decomposition_lookup.glyph_lookup.similarities_by_symbol,
            glyph_threshold=direct_component_pair_threshold,
            stroke_counts=decomposition_lookup.stroke_counts,
            )
        if not is_match:
            continue

        for source, target in ((query, candidate), (candidate, query)):
            if only_characters is not None and source not in only_characters:
                continue
            source_info = character_info.get(source)
            target_info = character_info.get(target)
            if not isinstance(source_info, dict) or not isinstance(target_info, dict):
                continue

            groups = source_info.get("similar_visual_chars")
            if not isinstance(groups, list) or not groups or not isinstance(groups[0], dict) or not isinstance(groups[0].get("characters"), list):
                source_info["similar_visual_chars"] = [{"characters": []}]
                groups = source_info["similar_visual_chars"]

            candidates = groups[0]["characters"]
            if any(isinstance(entry, dict) and entry.get("character") == target for entry in candidates):
                continue

            new_entry: dict[str, Any] = {
                "character": target,
                "pinyins": pinyins_for(target_info),
                "method": decomposition_method,
                "decomposition_component_in_character_info": True,
                "relation": CONTAINS_RELATION,
            }
            if pair_score is not None:
                new_entry["decomposition_glyph_score"] = round(pair_score, 4)
            candidates.append(new_entry)
            candidates.sort(key=lambda item: item.get("character", "") if isinstance(item, dict) else "")
            added_directed_edges += 1

    return added_directed_edges


def update_character_info(
    character_info: dict[str, dict[str, Any]],
    dictionary_records: dict[str, dict[str, Any]],
    config: RunConfig,
) -> tuple[int, int]:
    # Build all static lookup maps once per run.
    characters = sorted(character_info)
    character_set = set(characters)
    stroke_counts = build_stroke_counts(dictionary_records)
    phonetic_map = build_phonetic_map(dictionary_records, characters)
    decomposition_map = build_decomposition_map(dictionary_records, characters)
    radical_map = build_radical_map(dictionary_records, characters)

    match_context = MatchContext(
        characters=characters,
        character_info=character_info,
        stroke_counts=stroke_counts,
        phonetic_map=phonetic_map,
        max_stroke_gap=config.max_stroke_gap,
    )

    glyph_similarities_by_symbol: Optional[torch.Tensor] = None
    glyph_index_by_symbol: dict[str, int] = {}
    ssim_scores: Any = None
    ssim_index_by_character: dict[str, int] = {}

    # Decide which expensive resources are required for this run mode.
    need_decomposition_glyph = config.include_decomposition or config.use_decomposition
    need_glyph = config.method in ("glyph", "exp") or need_decomposition_glyph
    need_ssim = config.method in ("ssim", "exp")

    font_path = resolve_font_path(config.glyph_font, config.glyph_font_index)
    log(f"Font: {font_path} ({' '.join(font_path.load(56).getname())})")
    blank_characters = [character for character in characters if renders_blank(character, font_path)]
    if blank_characters:
        raise ValueError(
            f"Font {font_path} has no glyph for {''.join(blank_characters)}; "
            "pick another font/face with --glyph-font / --glyph-font-index."
        )

    if need_glyph:
        # Glyph lookup can include decomposition-only symbols, not just characters.
        device = resolve_torch_device(config.glyph_device)
        glyph_symbols = set(characters)
        if need_decomposition_glyph:
            components = collect_len3_decomposition_components(decomposition_map) - set(characters)
            blank_components = {component for component in components if renders_blank(component, font_path)}
            if blank_components:
                # No glyph -> no score: rules that need these components are skipped.
                log(f"Glyph setup: skipping {len(blank_components)} components the font cannot draw: {''.join(sorted(blank_components))}")
            glyph_symbols.update(components - blank_components)
        ordered_glyph_symbols = sorted(glyph_symbols)

        log(f"Glyph setup: building embeddings for {len(ordered_glyph_symbols)} symbols on {device.type}")
        embeddings = build_embeddings(ordered_glyph_symbols, font_path, device)
        glyph_similarities_by_symbol = similarity_matrix(embeddings, config.glyph_metric)
        glyph_index_by_symbol = {symbol: index for index, symbol in enumerate(ordered_glyph_symbols)}
        log("Glyph setup: similarity matrix ready")

    glyph_lookup: Optional[GlyphLookup] = None
    decomposition_lookup: Optional[DecompositionLookup] = None
    if glyph_similarities_by_symbol is not None:
        glyph_lookup = GlyphLookup(
            index_by_symbol=glyph_index_by_symbol,
            similarities_by_symbol=glyph_similarities_by_symbol,
        )
        decomposition_lookup = DecompositionLookup(
            decomposition_map=decomposition_map,
            radical_map=radical_map,
            character_set=character_set,
            glyph_lookup=glyph_lookup,
            stroke_counts=stroke_counts,
        )

    ssim_lookup: Optional[SsimLookup] = None
    if need_ssim:
        # SSIM matrix is loaded from cache when compatible, otherwise rebuilt.
        log(f"SSIM setup: preparing cached score matrix for {len(characters)} characters")
        ssim_scores, ssim_index_by_character = load_or_build_ssim_cache(
            cache_path=config.ssim_cache_path,
            refresh=config.refresh_ssim_cache,
            characters=characters,
            font_path=font_path,
            ssim_size=config.ssim_size,
        )
        ssim_lookup = SsimLookup(index_by_character=ssim_index_by_character, scores=ssim_scores)

    targets = [config.only_character] if config.only_character else characters
    updated = 0
    # This accumulator stores directed edges (A->B), not unique undirected pairs.
    total_directed_matches = 0
    started = time.time()
    progress_every = 25 if len(targets) > 100 else 10

    # Main query loop: compute or append candidates for each character.
    for index, query in enumerate(targets, start=1):
        info = character_info.get(query)
        if not isinstance(info, dict):
            continue

        if config.method == "glyph":
            assert glyph_lookup is not None
            matches = rank_glyph(
                query,
                match_context,
                glyph_lookup,
                float(config.threshold),
                config.use_phonetic,
            )
        elif config.method == "ssim":
            assert ssim_lookup is not None
            matches = rank_ssim(
                query,
                match_context,
                ssim_lookup,
                float(config.threshold),
                config.use_phonetic,
            )
        elif config.method == "exp":
            assert decomposition_lookup is not None and ssim_lookup is not None
            matches = rank_exp(
                query,
                match_context,
                ssim_lookup,
                decomposition_lookup,
                config.glyph_threshold,
                config.ssim_threshold,
                config.use_phonetic,
                config.use_decomposition,
            )
        else:
            raise ValueError(f"Unsupported method: {config.method}")

        # Optional append steps run after the core ranking pass.
        if config.include_phonetic:
            matches = append_phonetic_entries(
                query=query,
                matches=matches,
                characters=characters,
                char_info=character_info,
                phonetic_map=phonetic_map,
            )
        if config.include_decomposition:
            assert decomposition_lookup is not None
            matches = append_decomposition_entries(
                query=query,
                matches=matches,
                characters=characters,
                char_info=character_info,
                decomposition_lookup=decomposition_lookup,
            )

        character_info[query]["similar_visual_chars"] = [{"characters": matches}] if matches else []
        updated += 1
        total_directed_matches += len(matches)

        if index % progress_every == 0 or index == len(targets):
            elapsed = time.time() - started
            rate = index / elapsed if elapsed > 0 else 0.0
            eta_seconds = (len(targets) - index) / rate if rate > 0 else 0.0
            log(
                f"Progress {index}/{len(targets)} | updated={updated} | "
                f"matches={total_directed_matches} | elapsed={elapsed:.1f}s | eta={eta_seconds:.1f}s"
            )

    # Enforce direct component-pair symmetry after per-query generation.
    if (config.include_decomposition or config.use_decomposition) and decomposition_lookup is not None:
        added_symmetric = apply_symmetric_direct_component_pairs(
            character_info=character_info,
            decomposition_lookup=decomposition_lookup,
            direct_component_pair_threshold=DECOMPOSITION_THRESHOLDS[2],
            only_characters=set(targets),
        )
        if added_symmetric > 0:
            total_directed_matches += added_symmetric

    return updated, total_directed_matches


def restore_full_similar_lists(character_info: dict[str, dict[str, Any]], full_path: Path) -> None:
    """Start from the detailed similar-character lists (the deployed file only has slim ones).

    Only matters for --character runs: a full run regenerates every list anyway.
    """
    if not full_path.exists():
        return
    try:
        full = json.loads(full_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        log(f"WARNING: could not read {full_path}; starting from {DEFAULT_CHARACTER_INFO_PATH.name} lists")
        return
    for character, info in character_info.items():
        full_info = full.get(character)
        if isinstance(info, dict) and isinstance(full_info, dict) and "similar_visual_chars" in full_info:
            info["similar_visual_chars"] = full_info["similar_visual_chars"]


def slim_character_info(character_info: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
    """Copy of character_info whose similar-character entries keep only SLIM_ENTRY_FIELDS."""
    slim: dict[str, dict[str, Any]] = {}
    for character, info in character_info.items():
        if not isinstance(info, dict):
            slim[character] = info
            continue
        out = dict(info)
        groups = info.get("similar_visual_chars")
        if isinstance(groups, list):
            out["similar_visual_chars"] = [
                {
                    **{key: value for key, value in group.items() if key != "characters"},
                    "characters": [
                        {field: entry[field] for field in SLIM_ENTRY_FIELDS if field in entry}
                        for entry in group.get("characters", [])
                        if isinstance(entry, dict)
                    ],
                }
                if isinstance(group, dict)
                else group
                for group in groups
            ]
        slim[character] = out
    return slim


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--method",
        choices=("glyph", "ssim", "exp"),
        required=True,
        help="Similarity method to run.",
    )
    parser.add_argument("--threshold", type=float, help="Minimum score threshold for glyph/ssim methods.")
    parser.add_argument("--max-stroke-gap", type=int, default=2, help="Maximum stroke count difference (default: 2).")
    parser.add_argument("--character", help="Update one character only.")
    parser.add_argument("--dry-run", action="store_true", help="Compute results without writing character_info.json.")
    parser.add_argument(
        "--include-decomposition",
        action="store_true",
        default=include_decomposition_default,
        help="Append extra decomposition-only matches (length>=4 single-diff, length-3 hybrid glyph rules).",
    )

    parser.add_argument(
        "--character-info",
        type=Path,
        default=DEFAULT_CHARACTER_INFO_PATH,
        help="Deployed character_info.json: read as input, written back slim (similar chars keep only character + pinyins).",
    )
    parser.add_argument(
        "--full-output",
        type=Path,
        default=DEFAULT_FULL_OUTPUT_PATH,
        help="Full character_info.json with all similarity scores, for local checking (default: scrap/character_info_full.json).",
    )
    parser.add_argument("--dictionary", type=Path, default=DEFAULT_DICTIONARY_PATH, help="Path to dictionary.json.")

    parser.add_argument(
        "--glyph-metric",
        choices=("cosine", "euclidean", "euclidian", "tanh"),
        default=glyph_method,
        help="Glyph metric (used by glyph/exp).",
    )
    parser.add_argument("--glyph-font", help="Font path for glyph rendering.")
    parser.add_argument(
        "--glyph-font-index",
        type=int,
        help="Face index inside a .ttc font collection (default: PingFang SC = 2 for the built-in font, else 0).",
    )
    parser.add_argument("--glyph-device", choices=("auto", "cpu", "mps"), default="auto", help="Torch device for glyph embedding.")
    parser.add_argument("--ssim-size", type=int, default=64, help="Rendered glyph image size for SSIM (default: 64).")
    parser.add_argument("--ssim-cache", type=Path, default=DEFAULT_SSIM_CACHE, help="Cache file for pairwise SSIM score matrix.")
    parser.add_argument("--refresh-ssim-cache", action="store_true", help="Rebuild SSIM score cache even if one already exists.")

    parser.add_argument("--glyph-threshold", type=float, help="Unused (exp mode uses EXP_* constants).")
    parser.add_argument("--ssim-threshold", type=float, help="Unused (exp mode uses EXP_* constants).")

    parser.add_argument(
        "--include-phonetic",
        action="store_true",
        default=include_phonetic_default,
        help="Append extra phonetic-only matches (renamed from include-naive).",
    )
    parser.add_argument(
        "--include-naive",
        action="store_true",
        help="Deprecated alias for --include-phonetic.",
    )
    parser.add_argument(
        "--use-phonetic",
        action="store_true",
        default=use_phonetic_default,
        help="Exp mode: include phonetic relation metadata on candidates.",
    )
    parser.add_argument(
        "--use-decomposition",
        action="store_true",
        default=use_decomposition_default,
        help="Exp mode: include decomposition relation metadata on candidates.",
    )
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    try:
        args.glyph_metric = normalize_glyph_metric(args.glyph_metric)
    except ValueError as error:
        parser.error(str(error))

    if args.threshold is not None and not 0 <= args.threshold <= 1:
        parser.error("--threshold must be between 0 and 1.")

    if args.glyph_threshold is not None and not 0 <= args.glyph_threshold <= 1:
        parser.error("--glyph-threshold must be between 0 and 1.")
    if args.ssim_threshold is not None and not 0 <= args.ssim_threshold <= 1:
        parser.error("--ssim-threshold must be between 0 and 1.")

    if args.max_stroke_gap < 0:
        parser.error("--max-stroke-gap must be non-negative.")
    if args.ssim_size <= 0:
        parser.error("--ssim-size must be positive.")

    if args.method in ("glyph", "ssim") and args.threshold is None:
        parser.error("--threshold is required for glyph and ssim methods.")

    include_phonetic = args.include_phonetic or args.include_naive

    try:
        character_info = json.loads(args.character_info.read_text(encoding="utf-8"))
        restore_full_similar_lists(character_info, args.full_output)
        dictionary_records = load_dictionary_records(args.dictionary)
    except (OSError, json.JSONDecodeError, ValueError) as error:
        log(f"ERROR: {error}")
        return 1

    log(
        f"Starting method={args.method}, threshold={args.threshold}, max_stroke_gap={args.max_stroke_gap}, "
        f"target={args.character or 'ALL'}, dry_run={args.dry_run}, "
        f"exp_thresholds=(glyph:{args.glyph_threshold}, ssim:{args.ssim_threshold}), "
        f"include_phonetic={include_phonetic}, include_decomposition={args.include_decomposition}, "
        f"use_phonetic={args.use_phonetic}, use_decomposition={args.use_decomposition}"
    )

    try:
        run_config = RunConfig(
            method=args.method,
            only_character=args.character,

            threshold=args.threshold,
            glyph_threshold=args.glyph_threshold,
            ssim_threshold=args.ssim_threshold,

            max_stroke_gap=args.max_stroke_gap,

            use_phonetic=args.use_phonetic,
            use_decomposition=args.use_decomposition,
            include_phonetic=include_phonetic,
            include_decomposition=args.include_decomposition,

            glyph_metric=args.glyph_metric,
            glyph_font=args.glyph_font,
            glyph_font_index=args.glyph_font_index,
            glyph_device=args.glyph_device,

            ssim_size=args.ssim_size,
            ssim_cache_path=args.ssim_cache,
            refresh_ssim_cache=args.refresh_ssim_cache,
        )

        updated, total_directed_matches = update_character_info(
            character_info=character_info,
            dictionary_records=dictionary_records,
            config=run_config,
        )
    except Exception as error:
        log(f"ERROR: {error}")
        return 1

    if not args.dry_run:
        args.full_output.write_text(json.dumps(character_info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        args.character_info.write_text(
            json.dumps(slim_character_info(character_info), ensure_ascii=False, separators=(",", ":")) + "\n",
            encoding="utf-8",
        )
        log(f"Wrote full output to {args.full_output} and slim output to {args.character_info}")

    action = "Would update" if args.dry_run else "Updated"
    log(f"{action} {updated} entries, {total_directed_matches} directed matches.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
