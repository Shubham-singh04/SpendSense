"""The palette must stay readable and consistent: contrast checks and one source of truth for the colours."""
import re

from src import config as C
from src.config import ROOT


def luminance(hex_color):
    r, g, b = (int(hex_color[i:i + 2], 16) / 255 for i in (1, 3, 5))
    lin = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in (r, g, b)]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


def contrast(a, b):
    la, lb = sorted((luminance(a), luminance(b)), reverse=True)
    return (la + 0.05) / (lb + 0.05)


def test_all_palette_values_are_hex():
    names = [n for n in dir(C) if n.startswith("COLOR_") and isinstance(getattr(C, n), str)]
    assert names and all(re.fullmatch(r"#[0-9A-Fa-f]{6}", getattr(C, n)) for n in names)
    assert all(re.fullmatch(r"#[0-9A-Fa-f]{6}", c) for c in C.COLOR_SEQUENCE + list(C.CATEGORY_COLORS.values()))


def test_text_is_readable_on_backgrounds_wcag_aa():
    assert contrast(C.COLOR_TEXT, C.COLOR_BG) >= 7                      # body text on the page
    assert contrast(C.COLOR_TEXT, C.COLOR_PANEL) >= 7                   # body text on cards
    assert contrast(C.COLOR_MUTED, C.COLOR_PANEL) >= 4.5                # secondary text on cards
    assert contrast(C.COLOR_BG, C.COLOR_PRIMARY) >= 4.5                 # dark text on saffron buttons
    for accent in (C.COLOR_PRIMARY, C.COLOR_TEAL, C.COLOR_ROSE, C.COLOR_LILAC, C.COLOR_SKY):
        assert contrast(accent, C.COLOR_PANEL) >= 3                     # accents and chart lines stay visible


def test_every_category_has_one_fixed_colour_and_they_are_distinct():
    assert set(C.ALL_CATEGORIES) <= set(C.CATEGORY_COLORS)
    expense_colours = [C.CATEGORY_COLORS[c] for c in C.EXPENSE_CATEGORIES]
    assert len(set(expense_colours)) == len(expense_colours)


def test_streamlit_theme_file_matches_the_python_palette():
    toml = (ROOT / ".streamlit" / "config.toml").read_text()
    pairs = {"primaryColor": C.COLOR_PRIMARY, "backgroundColor": C.COLOR_BG,
             "secondaryBackgroundColor": C.COLOR_PANEL, "textColor": C.COLOR_TEXT}
    for key, value in pairs.items():
        assert re.search(rf'{key}\s*=\s*"{value}"', toml, re.I), key
