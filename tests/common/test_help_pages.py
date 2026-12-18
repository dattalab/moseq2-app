"""The help pages the packages point to (``moseq2_common.help_pages``): each named as a topic, not a question, and
every link, setting and message that points to one uses the declared name.
"""

from __future__ import annotations

import re
from pathlib import Path

from moseq2_common import help_pages

PAGES = [getattr(help_pages, name) for name in help_pages.__all__ if name.endswith("_PAGE")]
ROOT = Path(__file__).resolve().parents[2]


def test_each_page_is_a_short_topic_in_sentence_case():
    """No question mark, no "How do I" or "Why", and only the first word capitalized."""
    assert len(PAGES) == 5
    for page in PAGES:
        assert "?" not in page and not page.startswith(("How ", "Why ")), page
        first, *rest = page.split()
        assert first[0].isupper() and all(not word[0].isupper() for word in rest), page


def test_a_page_s_address_is_its_name_with_hyphens():
    assert help_pages.wiki_link("Applying a model to new recordings") == \
        "https://github.com/dattalab/moseq2-app/wiki/Applying-a-model-to-new-recordings"


def test_no_package_names_a_help_page_as_a_question():
    """Nothing the packages show, Python or the notebook's scripts, links a page by a question."""
    sources = [*ROOT.glob("moseq2_app/**/*.py"), *ROOT.glob("moseq2_app/**/*.js"), *ROOT.glob("packages/*/moseq2_*/**/*.py"),
               *ROOT.glob("notebooks/*.ipynb")]
    found = [f"{path.relative_to(ROOT)}: {match}" for path in sources
             for match in re.findall(r"(?:How do I|Why do you)[^\"\n]*\?", path.read_text(encoding="utf-8"))]
    assert found == []


def test_the_apply_model_window_links_its_page_and_the_messages_offering_it_name_it():
    from moseq2_app.notebook.apply import ApplyWidget
    from moseq2_extract.options import CableOptions
    from moseq2_model.project import ADDED_NOTE
    from moseq2_viz.project import LABELS_MISMATCH_FIX

    assert ApplyWidget.help_page.default() == {"page": help_pages.APPLY_PAGE,
                                               "link": help_pages.wiki_link(help_pages.APPLY_PAGE)}
    assert f'"{help_pages.APPLY_PAGE}"' in ADDED_NOTE and f'"{help_pages.APPLY_PAGE}"' in LABELS_MISMATCH_FIX
    import dataclasses

    tethered = next(f for f in dataclasses.fields(CableOptions) if f.name == "tethered")
    assert help_pages.ANIMALS_PAGE in repr(tethered.metadata)
