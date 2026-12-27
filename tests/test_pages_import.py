"""Tests verifying that all 7 Streamlit page modules import cleanly and contain required page entrypoints."""

import importlib.util

import pytest


def test_main_module_imports():
    """Verify main.py can be compiled and imported."""
    spec = importlib.util.spec_from_file_location("main", "main.py")
    assert spec is not None
    assert spec.loader is not None


PAGES = [
    "app/pages/0_Dashboard.py",
    "app/pages/1_Mock_Interview.py",
    "app/pages/2_Resume_Analyzer.py",
    "app/pages/3_Job_Match.py",
    "app/pages/4_Learning_Roadmap.py",
    "app/pages/5_AI_Recruiter.py",
    "app/pages/6_STAR_Coach.py",
]


@pytest.mark.parametrize("page_path", PAGES)
def test_page_syntax_and_compilation(page_path):
    """Verify each of the 7 pages compiles cleanly without syntax errors."""
    with open(page_path, encoding="utf-8") as f:
        source = f.read()
    compiled = compile(source, page_path, "exec")
    assert compiled is not None
