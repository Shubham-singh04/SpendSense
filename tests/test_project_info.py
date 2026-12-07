import re

from streamlit.testing.v1 import AppTest

from src import config as C
from src.config import ROOT


def test_team_details_are_filled_in():
    assert len(C.TEAM) == 4
    assert all(re.fullmatch(r"1MV24CD\d{3}", usn) for _, usn in C.TEAM) and len({usn for _, usn in C.TEAM}) == 4
    assert C.COLLEGE == "Sir M. Visvesvaraya Institute of Technology" and C.GUIDE == "Dr. Suhas"
    assert all("Your " not in text for text in (C.AUTHOR, C.COLLEGE, C.GUIDE))


def test_about_page_lists_everyone_without_logging_in():
    at = AppTest.from_file(str(ROOT / "pages" / "7_About_Project.py"), default_timeout=60).run()
    assert not at.exception
    page_text = " ".join(m.value for m in at.markdown)
    for name, usn in C.TEAM:
        assert f"{name} ({usn})" in page_text
    assert "Dr. Suhas" in page_text and "Sir M. Visvesvaraya Institute of Technology" in page_text
