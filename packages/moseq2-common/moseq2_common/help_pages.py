"""The help pages the six packages point a person to, by name.

Each page is named as a short topic in sentence case ("Fine-tuning the
segmentation model"), never as a question, and the name is the page's title on
the wiki, the text of every link to it and, through ``wiki_link``, its address.
A message, setting or GUI that points to a page uses the name declared here.
"""

from __future__ import annotations

from urllib.parse import quote

__all__ = ["ANIMALS_PAGE", "APPLY_PAGE", "FLIP_PAGE", "REPORT_PAGE", "SEGMENTATION_PAGE", "WIKI", "wiki_link"]

#: The wiki's address.
WIKI = "https://github.com/dattalab/moseq2-app/wiki/"

#: The help pages (Claude's drafts of the names, for John).
REPORT_PAGE = "Reporting a problem early in extraction"
SEGMENTATION_PAGE = "Fine-tuning the segmentation model"
FLIP_PAGE = "Fine-tuning the head and tail classifier"
APPLY_PAGE = "Applying a model to new recordings"
ANIMALS_PAGE = "Animals with a cable or implant"


def wiki_link(page: str) -> str:
    """The wiki address of the page titled ``page``."""
    return WIKI + quote(page.replace(" ", "-"), safe="-")
