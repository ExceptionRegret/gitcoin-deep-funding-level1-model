from pathlib import Path
import sys

from docx import Document


def flush_paragraph(document: Document, paragraph_lines: list[str]) -> None:
    if not paragraph_lines:
        return
    document.add_paragraph(" ".join(paragraph_lines).strip())
    paragraph_lines.clear()


def main() -> None:
    if len(sys.argv) != 3:
        raise SystemExit(
            "Usage: python generate_level1_writeup_docx.py <input_md> <output_docx>"
        )

    input_path = Path(sys.argv[1])
    output_path = Path(sys.argv[2])

    lines = input_path.read_text(encoding="utf-8").splitlines()
    document = Document()

    pending_paragraph: list[str] = []

    for raw_line in lines:
        line = raw_line.rstrip()
        stripped = line.strip()

        if not stripped:
            flush_paragraph(document, pending_paragraph)
            continue

        if stripped.startswith("# "):
            flush_paragraph(document, pending_paragraph)
            document.add_heading(stripped[2:].strip(), level=0)
            continue

        if stripped.startswith("## "):
            flush_paragraph(document, pending_paragraph)
            document.add_heading(stripped[3:].strip(), level=1)
            continue

        if stripped.startswith("### "):
            flush_paragraph(document, pending_paragraph)
            document.add_heading(stripped[4:].strip(), level=2)
            continue

        if stripped.startswith("- "):
            flush_paragraph(document, pending_paragraph)
            document.add_paragraph(stripped[2:].strip(), style="List Bullet")
            continue

        if stripped[0].isdigit() and ". " in stripped[:4]:
            flush_paragraph(document, pending_paragraph)
            document.add_paragraph(stripped, style="List Number")
            continue

        if stripped.startswith("`") and stripped.endswith("`"):
            flush_paragraph(document, pending_paragraph)
            paragraph = document.add_paragraph()
            paragraph.add_run(stripped.strip("`"))
            continue

        pending_paragraph.append(stripped)

    flush_paragraph(document, pending_paragraph)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    document.save(output_path)


if __name__ == "__main__":
    main()
