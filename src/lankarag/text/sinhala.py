"""Sinhala text handling: legacy-font conversion, Unicode repair, language detection.

Sri Lankan government PDFs come in two broken flavours:

1. **FM Abhaya (legacy ASCII font).** The PDF text layer is Latin ASCII ("yjq,a jHdmdr") that
   only *renders* as Sinhala because of the font. We convert span-by-span, and only spans
   set in an FM font, so English numerals/section numbers in Times are left untouched.
2. **Unicode with InDesign ToUnicode artefacts.** Real Sinhala code points, but vowel signs
   are duplicated ("අංංක" for "අංක") and stray glyph-ids leak out as Latin-Extended or
   spacing-modifier characters.

The FM Abhaya mapping is vendored from akuruAI/Pandukabhaya (MIT, see data/LICENSE.pandukabhaya).
"""

from __future__ import annotations

import json
import re
import unicodedata
from functools import lru_cache
from pathlib import Path

SINHALA_RANGE = (0x0D80, 0x0DFF)
_SINHALA_CHAR = re.compile(r"[඀-෿]")
_LATIN_LETTER = re.compile(r"[A-Za-z]")

# Glyph sequences the upstream mapping gets wrong, found by eyeballing converted Acts.
_FM_OVERRIDES = {
    "fþ": "ඡේ",  # පරිච්ඡේදය (chapter); upstream yields "ෙඡ්"
}

# Dependent signs that never legitimately repeat back-to-back in Sinhala orthography.
_DEPENDENT_SIGNS = "ංඃ්ා-ෟෲෳ"
_REPEATED_SIGN = re.compile(rf"([{_DEPENDENT_SIGNS}])\1+")
# Junk produced by broken ToUnicode CMaps: replacement char, spacing modifiers, and the
# Latin Extended-A/B block (no legitimate use in this corpus).
_CMAP_JUNK = re.compile(r"[�ʰ-˿Ā-ɏ]")
# A pre-base vowel sign ("ෙ" etc.) must follow a consonant. One that starts a word means a
# legacy-font reordering failure; we count these as a conversion-quality signal.
_ORPHAN_PREBASE = re.compile(r"(?:^|(?<=[\s(]))[ෙ-ෛ]")


class FMAbhayaConverter:
    def __init__(self, mapping_path: Path | None = None) -> None:
        path = mapping_path or Path(__file__).parent / "data" / "fm_abhaya.json"
        data = json.loads(path.read_text(encoding="utf-8"))["mappings"]
        self._rules: dict[str, str] = data.get("rules") or {}
        letters = {**data["singles"], **data["combos"], **_FM_OVERRIDES}
        self._letters = letters
        # Longest-first alternation == greedy longest-match tokenisation of glyph sequences.
        self._letters_re = re.compile(
            "|".join(re.escape(k) for k in sorted(letters, key=len, reverse=True))
        )
        self._rules_re = (
            re.compile("|".join(re.escape(k) for k in self._rules)) if self._rules else None
        )

    def convert(self, text: str) -> str:
        if self._rules_re is not None:
            text = self._rules_re.sub(lambda m: self._rules[m.group(0)], text)
        return self._letters_re.sub(lambda m: self._letters[m.group(0)], text)


@lru_cache(maxsize=1)
def fm_converter() -> FMAbhayaConverter:
    return FMAbhayaConverter()


def is_fm_font(font_name: str) -> bool:
    # Subset-prefixed names look like "CCCCLI+FMAbhaya" / "FMAbabld,Bold".
    return "FMA" in font_name.split("+")[-1]


def repair_unicode_sinhala(text: str) -> str:
    text = _CMAP_JUNK.sub("", text)
    text = _REPEATED_SIGN.sub(r"\1", text)
    return unicodedata.normalize("NFC", text)


def normalize_text(text: str) -> str:
    """Normalisation applied to every extracted string regardless of language."""
    text = unicodedata.normalize("NFC", text)
    text = text.replace(" ", " ").replace("\t", " ")
    text = text.replace("’", "'").replace("‘", "'")
    text = text.replace("“", '"').replace("”", '"')
    return re.sub(r"[ ]{2,}", " ", text)


def orphan_prebase_count(text: str) -> int:
    return len(_ORPHAN_PREBASE.findall(text))


def sinhala_ratio(text: str) -> float:
    si = len(_SINHALA_CHAR.findall(text))
    la = len(_LATIN_LETTER.findall(text))
    return si / (si + la) if si + la else 0.0


def detect_language(text: str) -> str:
    """'si' or 'en'. Script-based: good enough for a two-language system, zero latency."""
    return "si" if sinhala_ratio(text) >= 0.3 else "en"
