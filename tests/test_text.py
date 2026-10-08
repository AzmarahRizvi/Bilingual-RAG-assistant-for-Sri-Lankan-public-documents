from lankarag.index.bm25 import tokenize
from lankarag.text.sinhala import (
    detect_language,
    fm_converter,
    is_fm_font,
    orphan_prebase_count,
    repair_unicode_sinhala,
)


def test_fm_abhaya_conversion_real_lines():
    # Lines taken from the Sinhala Inland Revenue Act PDF text layer.
    c = fm_converter()
    assert c.convert("yjq,a whs;slrejka w;r fnokq ,eìh hq;= h'") == (
        "හවුල් අයිතිකරුවන් අතර බෙදනු ලැබිය යුතු ය."
    )
    assert c.convert("2017 wxl 24 ork foaYSh wdodhï mk;") == "2017 අංක 24 දරන දේශීය ආදායම් පනත"
    assert c.convert("^2&") == "(2)"


def test_fm_override_chapter_word():
    assert fm_converter().convert("mßÉfþoh") == "පරිච්ඡේදය"


def test_fm_font_detection():
    assert is_fm_font("CCCCLI+FMAbhaya")
    assert is_fm_font("FMAbabld,Bold")
    assert not is_fm_font("TimesNewRoman")
    assert not is_fm_font("PVNYYK+IskoolaPota")


def test_repair_indesign_artefacts():
    assert repair_unicode_sinhala("අංංක") == "අංක"
    assert repair_unicode_sinhala("දේේශීය ආදාායම්") == "දේශීය ආදායම්"
    assert repair_unicode_sinhala("සංංශෝˤෝ˪ධන") == "සංශෝධන"
    assert repair_unicode_sinhala("කෙ�ටුම්පත") == "කෙටුම්පත"


def test_orphan_prebase_signal():
    assert orphan_prebase_count("ෙක") == 1
    assert orphan_prebase_count("කෙ") == 0


def test_detect_language():
    assert detect_language("What is the tax rate?") == "en"
    assert detect_language("බදු අනුපාතය කීයද?") == "si"
    assert detect_language("section 52A ගැන කියන්න") == "si"


def test_bm25_tokenizer_keeps_sinhala_words_whole():
    toks = tokenize("ශ්‍රී ලංකා ආදායම් බද්ද")
    assert toks == ["ශ්රී", "ලංකා", "ආදායම්", "බද්ද"]


def test_bm25_tokenizer_drops_lone_zwj():
    assert tokenize("a \u200d b") == ["b"]


def test_bm25_tokenizer_normalises_amounts_and_drops_stopwords():
    assert tokenize("Rs. 1,200,000 of the income") == ["rs", "1200000", "income"]
