"""Split the handbook Markdown into section chunks."""
from __future__ import annotations

import re
from dataclasses import dataclass

CHAPTER_RE = re.compile(r"^##\s+(.+?)\s*$")
SECTION_RE = re.compile(r"^###\s+([A-Z]\.\d+|\d+\.\d+)\s+(.+?)\s*$")


@dataclass
class Section:
    """One numbered section from the employee handbook."""

    section_id: str
    title: str
    chapter: str
    text: str
    is_superseded: bool = False

    @property
    def label(self) -> str:
        """Return the section heading as shown in the handbook, e.g. '4.2 Earned leave'."""
        return f"{self.section_id} {self.title}"


def parse_sections(markdown: str) -> list[Section]:
    """Parse handbook Markdown into Section objects by ### headings."""
    sections: list[Section] = []
    current_chapter = ""
    current_id: str | None = None
    current_title = ""
    body_lines: list[str] = []

    def save_current() -> None:
        if current_id is None:
            return
        body = "\n".join(body_lines).strip()
        superseded = current_id.startswith("A.") or "appendix a" in current_chapter.lower()
        sections.append(
            Section(
                section_id=current_id,
                title=current_title,
                chapter=current_chapter,
                text=body,
                is_superseded=superseded,
            )
        )

    for line in markdown.splitlines():
        sec_match = SECTION_RE.match(line)
        if sec_match:
            save_current()
            current_id = sec_match.group(1)
            current_title = sec_match.group(2)
            body_lines = []
            continue

        chap_match = CHAPTER_RE.match(line)
        if chap_match:
            save_current()
            current_id = None
            current_title = ""
            body_lines = []
            current_chapter = chap_match.group(1)
            continue

        if current_id is not None:
            body_lines.append(line)

    save_current()
    return sections
