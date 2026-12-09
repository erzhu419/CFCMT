"""Build COMMTR_Manuscript_CFCMT_LQ.docx directly from the official COMMTR Word template.

Pipeline:
1. Parse verified BibTeX (`references.bib`) -> COMMTR Author-Year citations + alphabetized reference list.
2. Convert all prose + LaTeX math via Pandoc 3.8.3 into native Microsoft Word OMML (<m:oMath>).
3. Clone official COMMTR_Manuscript Template.docx shell (preserving official header banner,
   page-1 affiliation + CC BY 4.0 + SciOpen logo footer, pages 2+ logo footer, page geometry,
   and 2-column section layout).
4. Inject formatted Title/Authors/Abstract/Keywords, 2-column decimal-headed body with OMML
   numbered equations, 3 native COMMTR tables (Times New Roman, 3-line borders), 5 embedded figures
   (matching the separate 600-dpi TIFFs), and all mandatory back-matter declarations & biographies.
"""

from __future__ import annotations

import copy
import os
import re
import shutil
import subprocess
import tempfile
import zipfile
from pathlib import Path
from lxml import etree
from PIL import Image

REPO = Path("/home/erzhu419/mine_code/CFCMT")
TPL_DOCX = Path("/mnt/c/Users/erzhu/.gemini/antigravity/brain/db681eba-4c37-4746-9ff6-073d1097481a/.user_uploaded/media_1796775887041_b99779d9.docx")
BIB_PATH = REPO / "paper/Haoming Li Version/references.bib"
OUT_DIR = REPO / "paper/COMMTR_Submission_20261209/01_Manuscript"
SRC_MD = OUT_DIR / "COMMTR_Manuscript_Source.md"
FIG_DIR = OUT_DIR / "figures"
OUT_DOCX = OUT_DIR / "COMMTR_Manuscript_CFCMT_LQ.docx"
PANDOC_WIN = "/mnt/d/anaconda3/Library/bin/pandoc.exe"

W_NS = "http://schemas.openxmlformats.org/wordprocessingml/2006/main"
R_NS = "http://schemas.openxmlformats.org/officeDocument/2006/relationships"
M_NS = "http://schemas.openxmlformats.org/officeDocument/2006/math"
WP_NS = "http://schemas.openxmlformats.org/drawingml/2006/wordprocessingDrawing"
A_NS = "http://schemas.openxmlformats.org/drawingml/2006/main"
PIC_NS = "http://schemas.openxmlformats.org/drawingml/2006/picture"
MC_NS = "http://schemas.openxmlformats.org/markup-compatibility/2006"
XML_NS = "http://www.w3.org/XML/1998/namespace"

W = f"{{{W_NS}}}"
R = f"{{{R_NS}}}"
M = f"{{{M_NS}}}"
WP = f"{{{WP_NS}}}"
A = f"{{{A_NS}}}"
PIC = f"{{{PIC_NS}}}"

# ---------------------------------------------------------------------
# 1. BibTeX Parser & COMMTR Citation / Reference Formatter
# ---------------------------------------------------------------------
LATEX_ACCENTS = {
    r'{\"u}': 'ü', r'{\"o}': 'ö', r'{\"a}': 'ä', r'{\"e}': 'ë',
    r"{\'A}": 'Á', r"{\'a}": 'á', r"{\'e}": 'é', r"{\'o}": 'ó', r"{\'i}": 'í', r"{\'E}": 'É',
    r'{\`a}': 'à', r'{\`e}': 'è', r'{\ss}': 'ß', r'{\c{c}}': 'ç',
}


def clean_tex_str(s: str) -> str:
    for k, v in LATEX_ACCENTS.items():
        s = s.replace(k, v)
    s = re.sub(r"\{([^{}]+)\}", r"\1", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def parse_bibtex(path: Path) -> dict[str, dict]:
    text = path.read_text(encoding="utf-8")
    entries = {}
    for m in re.finditer(r"@(\w+)\s*\{\s*([^,\s]+)\s*,(.*?)\n\}", text, re.S):
        etype, key, body = m.group(1).lower(), m.group(2).strip(), m.group(3)
        fields = {}
        for fm in re.finditer(r"(\w+)\s*=\s*(\{(?:[^{}]|\{[^{}]*\})*\}|\w+)", body, re.S):
            fk = fm.group(1).lower()
            fv = fm.group(2).strip()
            if fv.startswith("{") and fv.endswith("}"):
                fv = fv[1:-1]
            fields[fk] = clean_tex_str(fv)
        authors_raw = [a.strip() for a in re.split(r"\s+and\s+", fields.get("author", "")) if a.strip()]
        authors = []
        for a in authors_raw:
            if "," in a:
                last, first = [x.strip() for x in a.split(",", 1)]
            else:
                parts = a.split()
                last, first = parts[-1], " ".join(parts[:-1])
            initials = "".join(f"{p[0]}." for p in re.split(r"[\s\-]+", first) if p)
            authors.append((last, first, initials))
        entries[key] = {
            "type": etype,
            "key": key,
            "authors": authors,
            "year": fields.get("year", ""),
            "title": fields.get("title", ""),
            "journal": fields.get("journal", ""),
            "booktitle": fields.get("booktitle", ""),
            "volume": fields.get("volume", ""),
            "number": fields.get("number", ""),
            "pages": fields.get("pages", "").replace("--", "–"),
        }
    return entries


def author_cite_name(entry: dict) -> str:
    auths = entry["authors"]
    if len(auths) == 1:
        return auths[0][0]
    if len(auths) == 2:
        return f"{auths[0][0]} and {auths[1][0]}"
    return f"{auths[0][0]} et al."


def sort_key_entry(entry: dict) -> tuple:
    first_last = entry["authors"][0][0].lower()
    # Normalize leading diacritics for alphabetical order (Á -> a, Ö -> o)
    norm = first_last.replace("á", "a").replace("ö", "o").replace("ü", "u").replace("é", "e")
    return (norm, entry["year"], entry["title"].lower())


def assign_year_disambiguation(bib: dict[str, dict], cited_keys: list[str]) -> dict[str, str]:
    """Assign '2024a'/'2024b' when two cited entries share (author_cite_name, year)."""
    groups: dict[tuple[str, str], list[str]] = {}
    for k in cited_keys:
        gkey = (author_cite_name(bib[k]), bib[k]["year"])
        groups.setdefault(gkey, []).append(k)
    yr_map: dict[str, str] = {}
    for gkey, ks in groups.items():
        if len(ks) == 1:
            yr_map[ks[0]] = gkey[1]
        else:
            for idx, k in enumerate(sorted(ks, key=lambda x: sort_key_entry(bib[x]))):
                yr_map[k] = f"{gkey[1]}{chr(ord('a') + idx)}"
    return yr_map


def format_commtr_reference(entry: dict, disp_year: str) -> list[tuple[str, bool]]:
    """Return list of (text, is_italic) segments in exact COMMTR reference style."""
    auths = entry["authors"]
    shown = auths[:6]
    auth_parts = [f"{last}, {init}" for last, _, init in shown]
    auth_str = ", ".join(auth_parts)
    if len(auths) > 6:
        auth_str += ", et al."
    year = disp_year
    title = entry["title"].rstrip(".")
    segs: list[tuple[str, bool]] = [(f"{auth_str}, {year}. {title}. ", False)]
    if entry["type"] == "article":
        j = entry["journal"]
        segs.append((j, True))
        tail = ""
        if entry["volume"]:
            tail += f", {entry['volume']}"
            if entry["number"]:
                tail += f"({entry['number']})"
        if entry["pages"]:
            tail += f", {entry['pages']}"
        tail += "."
        segs.append((tail, False))
    else:
        bt = entry["booktitle"]
        segs.append(("In: ", False))
        segs.append((bt, True))
        tail = ""
        if entry["volume"]:
            tail += f", {entry['volume']}"
        if entry["pages"]:
            tail += f", {entry['pages']}"
        tail += "."
        segs.append((tail, False))
    return segs


def resolve_citations(text: str, bib: dict[str, dict]) -> tuple[str, list[str], dict[str, str]]:
    # Pass 1: collect all cited keys so year disambiguation (2019a/2019b, 2024a/2024b) is global
    cited: set[str] = set()
    for m in re.finditer(r"\[(@[a-zA-Z0-9_]+(?:\s*;\s*@[a-zA-Z0-9_]+)*)\]", text):
        for k in [x.strip().lstrip("@") for x in m.group(1).split(";") if x.strip()]:
            assert k in bib, f"Unknown citation key: {k}"
            cited.add(k)
    for m in re.finditer(r"(?<!\S)@([a-zA-Z0-9_]+)", text):
        k = m.group(1)
        assert k in bib, f"Unknown narrative citation key: {k}"
        cited.add(k)
    ordered_cited = sorted(cited, key=lambda k: sort_key_entry(bib[k]))
    yr_map = assign_year_disambiguation(bib, ordered_cited)

    def repl_paren(m: re.Match) -> str:
        keys = [k.strip().lstrip("@") for k in m.group(1).split(";") if k.strip()]
        keys_sorted = sorted(keys, key=lambda k: sort_key_entry(bib[k]))
        grouped: list[tuple[str, list[str]]] = []
        for k in keys_sorted:
            nm = author_cite_name(bib[k])
            yr = yr_map[k]
            if grouped and grouped[-1][0] == nm:
                grouped[-1][1].append(yr)
            else:
                grouped.append((nm, [yr]))
        parts = [f"{nm}, {', '.join(yrs)}" for nm, yrs in grouped]
        return "(" + "; ".join(parts) + ")"

    text = re.sub(r"\[(@[a-zA-Z0-9_]+(?:\s*;\s*@[a-zA-Z0-9_]+)*)\]", repl_paren, text)

    def repl_narr(m: re.Match) -> str:
        k = m.group(1)
        return f"{author_cite_name(bib[k])} ({yr_map[k]})"

    text = re.sub(r"(?<!\S)@([a-zA-Z0-9_]+)", repl_narr, text)
    return text, ordered_cited, yr_map


# ---------------------------------------------------------------------
# 2. Pandoc Batch Conversion of Markdown/LaTeX Paragraphs -> OMML XML
# ---------------------------------------------------------------------
def batch_pandoc_to_paragraphs(items: list[str]) -> list[etree._Element]:
    """Convert a list of Markdown+LaTeX chunks via Pandoc into <w:p> elements preserving native OMML."""
    sentinel_prefix = "ZZZMARKER"
    md_lines = []
    for idx, item in enumerate(items):
        md_lines.append(f"{sentinel_prefix}_{idx:04d}")
        md_lines.append("")
        md_lines.append(item)
        md_lines.append("")
    md_lines.append(f"{sentinel_prefix}_END")

    with tempfile.TemporaryDirectory() as td:
        in_md = Path(td) / "batch.md"
        out_docx = Path(td) / "batch.docx"
        in_md.write_text("\n".join(md_lines), encoding="utf-8")
        # Convert WSL path to Windows path for pandoc.exe
        in_win = subprocess.check_output(["wslpath", "-w", str(in_md)], text=True).strip()
        out_win = subprocess.check_output(["wslpath", "-w", str(out_docx)], text=True).strip()
        subprocess.run([PANDOC_WIN, in_win, "-f", "markdown+tex_math_dollars", "-t", "docx", "-o", out_win], check=True)
        with zipfile.ZipFile(out_docx) as zf:
            doc = etree.fromstring(zf.read("word/document.xml"))

    body = doc.find(f"{W}body")
    buckets: dict[int, list[etree._Element]] = {}
    cur_idx = None
    for el in body:
        if el.tag == f"{W}p":
            txt = "".join(t.text or "" for t in el.iter(f"{W}t")).strip()
            if txt.startswith(sentinel_prefix + "_"):
                suf = txt.split("_", 1)[1]
                cur_idx = None if suf == "END" else int(suf)
                continue
            if cur_idx is not None:
                buckets.setdefault(cur_idx, []).append(el)

    result = []
    for idx in range(len(items)):
        ps = buckets.get(idx, [])
        assert len(ps) >= 1, f"Pandoc produced no paragraph for item {idx}: {items[idx][:80]}"
        result.append(ps[0])
    return result


# ---------------------------------------------------------------------
# 3. OOXML Styling Helpers
# ---------------------------------------------------------------------
def make_rPr(font="Times New Roman", sz_half_pt=18, bold=False, italic=False, color=None, vert=None) -> etree._Element:
    rPr = etree.Element(f"{W}rPr")
    rFonts = etree.SubElement(rPr, f"{W}rFonts")
    rFonts.set(f"{W}ascii", font)
    rFonts.set(f"{W}hAnsi", font)
    rFonts.set(f"{W}cs", font)
    rFonts.set(f"{W}eastAsia", font)
    if bold:
        etree.SubElement(rPr, f"{W}b")
        etree.SubElement(rPr, f"{W}bCs")
    if italic:
        etree.SubElement(rPr, f"{W}i")
        etree.SubElement(rPr, f"{W}iCs")
    if color:
        c = etree.SubElement(rPr, f"{W}color")
        c.set(f"{W}val", color)
    sz = etree.SubElement(rPr, f"{W}sz")
    sz.set(f"{W}val", str(sz_half_pt))
    szCs = etree.SubElement(rPr, f"{W}szCs")
    szCs.set(f"{W}val", str(sz_half_pt))
    if vert:
        va = etree.SubElement(rPr, f"{W}vertAlign")
        va.set(f"{W}val", vert)
    return rPr


def style_pandoc_p(p: etree._Element, font="Times New Roman", sz_half_pt=18, jc="both",
                   space_before=0, space_after=40, line=216, first_line=0,
                   left_indent=0, hanging=0, keep_next=False, force_bold=False, color=None) -> etree._Element:
    p = copy.deepcopy(p)
    pPr = p.find(f"{W}pPr")
    if pPr is None:
        pPr = etree.Element(f"{W}pPr")
        p.insert(0, pPr)
    # Strip pandoc pStyle & numPr
    for old in list(pPr):
        if old.tag in (f"{W}pStyle", f"{W}numPr", f"{W}spacing", f"{W}ind", f"{W}jc", f"{W}keepNext"):
            pPr.remove(old)
    if keep_next:
        etree.SubElement(pPr, f"{W}keepNext")
    sp = etree.SubElement(pPr, f"{W}spacing")
    sp.set(f"{W}before", str(space_before))
    sp.set(f"{W}after", str(space_after))
    sp.set(f"{W}line", str(line))
    sp.set(f"{W}lineRule", "auto")
    if first_line or left_indent or hanging:
        ind = etree.SubElement(pPr, f"{W}ind")
        if left_indent:
            ind.set(f"{W}left", str(left_indent))
        if first_line:
            ind.set(f"{W}firstLine", str(first_line))
        if hanging:
            ind.set(f"{W}hanging", str(hanging))
    jce = etree.SubElement(pPr, f"{W}jc")
    jce.set(f"{W}val", jc)

    # Normalize every text run (leave OMML math runs with Cambria Math, only normalize size!)
    for r in p.findall(f"{W}r"):
        rPr = r.find(f"{W}rPr")
        is_b = force_bold or (rPr is not None and rPr.find(f"{W}b") is not None)
        is_i = (rPr is not None and rPr.find(f"{W}i") is not None)
        va_el = rPr.find(f"{W}vertAlign") if rPr is not None else None
        va = va_el.get(f"{W}val") if va_el is not None else None
        if rPr is not None:
            r.remove(rPr)
        r.insert(0, make_rPr(font=font, sz_half_pt=sz_half_pt, bold=is_b, italic=is_i, color=color, vert=va))

    # Normalize OMML math run sizes cleanly (inline math slightly smaller so Cambria Math matches Times New Roman x-height!)
    math_sz = max(14, sz_half_pt - 1)
    for mr in p.iter(f"{M}r"):
        rPr = mr.find(f"{W}rPr")
        if rPr is None:
            rPr = etree.Element(f"{W}rPr")
            mr.insert(0, rPr)
        for tag in (f"{W}sz", f"{W}szCs"):
            old = rPr.find(tag)
            if old is not None:
                rPr.remove(old)
            e = etree.SubElement(rPr, tag)
            e.set(f"{W}val", str(math_sz))
    for ctrl in p.iter(f"{M}ctrlPr"):
        rPr = ctrl.find(f"{W}rPr")
        if rPr is None:
            rPr = etree.SubElement(ctrl, f"{W}rPr")
        for tag in (f"{W}sz", f"{W}szCs"):
            old = rPr.find(tag)
            if old is not None:
                rPr.remove(old)
            e = etree.SubElement(rPr, tag)
            e.set(f"{W}val", str(math_sz))
    return p


def make_text_p(runs: list[tuple[str, bool, bool, str | None]], font="Times New Roman", sz_half_pt=18,
                jc="both", space_before=0, space_after=40, line=216, first_line=0, left_indent=0, hanging=0,
                keep_next=False, color=None) -> etree._Element:
    p = etree.Element(f"{W}p")
    pPr = etree.SubElement(p, f"{W}pPr")
    if keep_next:
        etree.SubElement(pPr, f"{W}keepNext")
    sp = etree.SubElement(pPr, f"{W}spacing")
    sp.set(f"{W}before", str(space_before))
    sp.set(f"{W}after", str(space_after))
    sp.set(f"{W}line", str(line))
    sp.set(f"{W}lineRule", "auto")
    if first_line or left_indent or hanging:
        ind = etree.SubElement(pPr, f"{W}ind")
        if left_indent:
            ind.set(f"{W}left", str(left_indent))
        if first_line:
            ind.set(f"{W}firstLine", str(first_line))
        if hanging:
            ind.set(f"{W}hanging", str(hanging))
    jce = etree.SubElement(pPr, f"{W}jc")
    jce.set(f"{W}val", jc)
    for txt, is_b, is_i, vert in runs:
        r = etree.SubElement(p, f"{W}r")
        r.append(make_rPr(font=font, sz_half_pt=sz_half_pt, bold=is_b, italic=is_i, color=color, vert=vert))
        t = etree.SubElement(r, f"{W}t")
        t.set(f"{{{XML_NS}}}space", "preserve")
        t.text = txt
    return p


def make_continuous_sect_p(num_cols: int, header_even_rid="rId10", header_rid="rId20", footer_even_rid="rId21", footer_def_rid="rId22") -> etree._Element:
    """Create a paragraph carrying a continuous section break with 1 or 2 columns (odd & even headers intact)."""
    p = etree.Element(f"{W}p")
    pPr = etree.SubElement(p, f"{W}pPr")
    sp = etree.SubElement(pPr, f"{W}spacing")
    sp.set(f"{W}before", "0")
    sp.set(f"{W}after", "0")
    sp.set(f"{W}line", "20")
    sp.set(f"{W}lineRule", "exact")
    sectPr = etree.SubElement(pPr, f"{W}sectPr")
    he = etree.SubElement(sectPr, f"{W}headerReference")
    he.set(f"{W}type", "even")
    he.set(f"{R}id", header_even_rid)
    hr = etree.SubElement(sectPr, f"{W}headerReference")
    hr.set(f"{W}type", "default")
    hr.set(f"{R}id", header_rid)
    fe = etree.SubElement(sectPr, f"{W}footerReference")
    fe.set(f"{W}type", "even")
    fe.set(f"{R}id", footer_even_rid)
    fd = etree.SubElement(sectPr, f"{W}footerReference")
    fd.set(f"{W}type", "default")
    fd.set(f"{R}id", footer_def_rid)
    tp = etree.SubElement(sectPr, f"{W}type")
    tp.set(f"{W}val", "continuous")
    pgSz = etree.SubElement(sectPr, f"{W}pgSz")
    pgSz.set(f"{W}w", "12240")
    pgSz.set(f"{W}h", "16160")
    pgMar = etree.SubElement(sectPr, f"{W}pgMar")
    pgMar.set(f"{W}top", "737")
    pgMar.set(f"{W}right", "851")
    pgMar.set(f"{W}bottom", "737")
    pgMar.set(f"{W}left", "851")
    pgMar.set(f"{W}header", "567")
    pgMar.set(f"{W}footer", "851")
    pgMar.set(f"{W}gutter", "0")
    cols = etree.SubElement(sectPr, f"{W}cols")
    if num_cols == 2:
        cols.set(f"{W}num", "2")
        cols.set(f"{W}space", "440")
    else:
        cols.set(f"{W}space", "40")
    return p


def make_equation_table(omml_p: etree._Element, eq_num: int, col_width_twips: int = 5040) -> etree._Element:
    """Borderless 2-cell table: [OMML equation centered | (eq_num) right-aligned]."""
    tbl = etree.Element(f"{W}tbl")
    tblPr = etree.SubElement(tbl, f"{W}tblPr")
    tblW = etree.SubElement(tblPr, f"{W}tblW")
    tblW.set(f"{W}w", str(col_width_twips))
    tblW.set(f"{W}type", "dxa")
    tblLayout = etree.SubElement(tblPr, f"{W}tblLayout")
    tblLayout.set(f"{W}type", "fixed")
    borders = etree.SubElement(tblPr, f"{W}tblBorders")
    for side in ("top", "left", "bottom", "right", "insideH", "insideV"):
        b = etree.SubElement(borders, f"{W}{side}")
        b.set(f"{W}val", "none")
    cellMar = etree.SubElement(tblPr, f"{W}tblCellMar")
    for side, v in [("top", "20"), ("bottom", "20"), ("left", "0"), ("right", "0")]:
        cm = etree.SubElement(cellMar, f"{W}{side}")
        cm.set(f"{W}w", v)
        cm.set(f"{W}type", "dxa")

    num_w = 560
    eq_w = col_width_twips - num_w
    grid = etree.SubElement(tbl, f"{W}tblGrid")
    for w in (eq_w, num_w):
        gc = etree.SubElement(grid, f"{W}gridCol")
        gc.set(f"{W}w", str(w))

    tr = etree.SubElement(tbl, f"{W}tr")
    # Cell 1: OMML math
    tc1 = etree.SubElement(tr, f"{W}tc")
    tcPr1 = etree.SubElement(tc1, f"{W}tcPr")
    tcW1 = etree.SubElement(tcPr1, f"{W}tcW")
    tcW1.set(f"{W}w", str(eq_w))
    tcW1.set(f"{W}type", "dxa")
    va1 = etree.SubElement(tcPr1, f"{W}vAlign")
    va1.set(f"{W}val", "center")
    eq_p = style_pandoc_p(omml_p, sz_half_pt=16, jc="center", space_before=30, space_after=30, line=240)
    tc1.append(eq_p)

    # Cell 2: (k)
    tc2 = etree.SubElement(tr, f"{W}tc")
    tcPr2 = etree.SubElement(tc2, f"{W}tcPr")
    tcW2 = etree.SubElement(tcPr2, f"{W}tcW")
    tcW2.set(f"{W}w", str(num_w))
    tcW2.set(f"{W}type", "dxa")
    va2 = etree.SubElement(tcPr2, f"{W}vAlign")
    va2.set(f"{W}val", "center")
    tc2.append(make_text_p([(f"({eq_num})", False, False, None)], sz_half_pt=17, jc="right", space_before=0, space_after=0, line=200))
    return tbl


def make_image_p(r_id: str, img_path: Path, max_width_cm: float, docpr_id: int) -> etree._Element:
    with Image.open(img_path) as im:
        w_px, h_px = im.size
    width_cm = max_width_cm
    height_cm = width_cm * (h_px / w_px)
    cx = int(round(width_cm * 360000))
    cy = int(round(height_cm * 360000))

    p = etree.Element(f"{W}p")
    pPr = etree.SubElement(p, f"{W}pPr")
    etree.SubElement(pPr, f"{W}keepNext")
    sp = etree.SubElement(pPr, f"{W}spacing")
    sp.set(f"{W}before", "40")
    sp.set(f"{W}after", "20")
    jc = etree.SubElement(pPr, f"{W}jc")
    jc.set(f"{W}val", "center")

    r = etree.SubElement(p, f"{W}r")
    drawing = etree.SubElement(r, f"{W}drawing")
    inline = etree.SubElement(drawing, f"{WP}inline", distT="0", distB="0", distL="0", distR="0")
    ext = etree.SubElement(inline, f"{WP}extent", cx=str(cx), cy=str(cy))
    etree.SubElement(inline, f"{WP}effectExtent", l="0", t="0", r="0", b="0")
    etree.SubElement(inline, f"{WP}docPr", id=str(docpr_id), name=f"Figure{docpr_id}")
    cNv = etree.SubElement(inline, f"{WP}cNvGraphicFramePr")
    etree.SubElement(cNv, f"{A}graphicFrameLocks", noChangeAspect="1")
    graphic = etree.SubElement(inline, f"{A}graphic")
    gdata = etree.SubElement(graphic, f"{A}graphicData", uri=PIC_NS)
    pic = etree.SubElement(gdata, f"{PIC}pic")
    nvPicPr = etree.SubElement(pic, f"{PIC}nvPicPr")
    etree.SubElement(nvPicPr, f"{PIC}cNvPr", id=str(docpr_id), name=img_path.name)
    etree.SubElement(nvPicPr, f"{PIC}cNvPicPr")
    blipFill = etree.SubElement(pic, f"{PIC}blipFill")
    blip = etree.SubElement(blipFill, f"{A}blip")
    blip.set(f"{R}embed", r_id)
    stretch = etree.SubElement(blipFill, f"{A}stretch")
    etree.SubElement(stretch, f"{A}fillRect")
    spPr = etree.SubElement(pic, f"{PIC}spPr")
    xfrm = etree.SubElement(spPr, f"{A}xfrm")
    etree.SubElement(xfrm, f"{A}off", x="0", y="0")
    etree.SubElement(xfrm, f"{A}ext", cx=str(cx), cy=str(cy))
    prstGeom = etree.SubElement(spPr, f"{A}prstGeom", prst="rect")
    etree.SubElement(prstGeom, f"{A}avLst")
    return p


def make_commtr_table(headers: list[str], rows: list[list[str]], col_widths: list[int],
                      aligns: list[str], sz_half_pt: int = 16, group_separators: set[int] | None = None,
                      keep_together: bool = False) -> etree._Element:
    """Create a COMMTR-compliant 3-line native Word table (Times New Roman, no bold/italic per Section 3.5)."""
    group_separators = group_separators or set()
    tbl = etree.Element(f"{W}tbl")
    tblPr = etree.SubElement(tbl, f"{W}tblPr")
    tblW = etree.SubElement(tblPr, f"{W}tblW")
    tblW.set(f"{W}w", str(sum(col_widths)))
    tblW.set(f"{W}type", "dxa")
    jc = etree.SubElement(tblPr, f"{W}jc")
    jc.set(f"{W}val", "center")
    tblLayout = etree.SubElement(tblPr, f"{W}tblLayout")
    tblLayout.set(f"{W}type", "fixed")
    borders = etree.SubElement(tblPr, f"{W}tblBorders")
    for side, val, sz in [("top", "single", "8"), ("bottom", "single", "8"),
                          ("left", "none", "0"), ("right", "none", "0"),
                          ("insideH", "none", "0"), ("insideV", "none", "0")]:
        b = etree.SubElement(borders, f"{W}{side}")
        b.set(f"{W}val", val)
        if sz != "0":
            b.set(f"{W}sz", sz)
            b.set(f"{W}color", "000000")
    cm = etree.SubElement(tblPr, f"{W}tblCellMar")
    for side, v in [("top", "22"), ("bottom", "22"), ("left", "45"), ("right", "45")]:
        e = etree.SubElement(cm, f"{W}{side}")
        e.set(f"{W}w", v)
        e.set(f"{W}type", "dxa")

    grid = etree.SubElement(tbl, f"{W}tblGrid")
    for w in col_widths:
        gc = etree.SubElement(grid, f"{W}gridCol")
        gc.set(f"{W}w", str(w))

    def add_row(cells: list[str], is_header=False, top_rule=False, bottom_rule=False, span_all=False, keep_row_next=False):
        tr = etree.SubElement(tbl, f"{W}tr")
        trPr = etree.SubElement(tr, f"{W}trPr")
        etree.SubElement(trPr, f"{W}cantSplit")
        if is_header:
            etree.SubElement(trPr, f"{W}tblHeader")
        if span_all:
            tc = etree.SubElement(tr, f"{W}tc")
            tcPr = etree.SubElement(tc, f"{W}tcPr")
            tcW = etree.SubElement(tcPr, f"{W}tcW")
            tcW.set(f"{W}w", str(sum(col_widths)))
            tcW.set(f"{W}type", "dxa")
            gs = etree.SubElement(tcPr, f"{W}gridSpan")
            gs.set(f"{W}val", str(len(col_widths)))
            if top_rule or bottom_rule:
                tb = etree.SubElement(tcPr, f"{W}tcBorders")
                if top_rule:
                    b = etree.SubElement(tb, f"{W}top")
                    b.set(f"{W}val", "single")
                    b.set(f"{W}sz", "4")
                    b.set(f"{W}color", "666666")
                if bottom_rule:
                    b = etree.SubElement(tb, f"{W}bottom")
                    b.set(f"{W}val", "single")
                    b.set(f"{W}sz", "4")
                    b.set(f"{W}color", "666666")
            tc.append(make_text_p([(cells[0], False, False, None)], font="Times New Roman", sz_half_pt=sz_half_pt, jc="left", space_before=10, space_after=10, line=195, keep_next=keep_row_next))
            return
        for c_txt, w, al in zip(cells, col_widths, aligns):
            tc = etree.SubElement(tr, f"{W}tc")
            tcPr = etree.SubElement(tc, f"{W}tcPr")
            tcW = etree.SubElement(tcPr, f"{W}tcW")
            tcW.set(f"{W}w", str(w))
            tcW.set(f"{W}type", "dxa")
            va = etree.SubElement(tcPr, f"{W}vAlign")
            va.set(f"{W}val", "center")
            if is_header or top_rule or bottom_rule:
                tb = etree.SubElement(tcPr, f"{W}tcBorders")
                if is_header:
                    b = etree.SubElement(tb, f"{W}bottom")
                    b.set(f"{W}val", "single")
                    b.set(f"{W}sz", "6")
                    b.set(f"{W}color", "000000")
                if top_rule:
                    b = etree.SubElement(tb, f"{W}top")
                    b.set(f"{W}val", "single")
                    b.set(f"{W}sz", "4")
                    b.set(f"{W}color", "888888")
                if bottom_rule:
                    b = etree.SubElement(tb, f"{W}bottom")
                    b.set(f"{W}val", "single")
                    b.set(f"{W}sz", "4")
                    b.set(f"{W}color", "888888")
            tc.append(make_text_p([(c_txt, False, False, None)], font="Times New Roman", sz_half_pt=sz_half_pt, jc=al, space_before=0, space_after=0, line=185, keep_next=keep_row_next))

    add_row(headers, is_header=True, keep_row_next=keep_together)
    for r_idx, row in enumerate(rows):
        kn = keep_together and (r_idx < len(rows) - 1)
        if len(row) == 1:
            add_row(row, top_rule=(r_idx > 0), bottom_rule=True, span_all=True, keep_row_next=kn)
        else:
            add_row(row, top_rule=(r_idx in group_separators), keep_row_next=kn)
    return tbl


# ---------------------------------------------------------------------
# 4. Data Definitions for Tables 1, 2, 3 (Exact Verified Numbers)
# ---------------------------------------------------------------------
def build_table1() -> tuple[str, etree._Element, str]:
    cap = "Table 1. Causal-factored physical mechanism specification in CFCMT-LQ."
    headers = ["Mech.", "Dim.", "Anchor", "Key deconfounded causal parents"]
    rows = [
        ["M1a", "28", "Eq. (7)", "Shared core (9); shockwave and conservation queues, raw anchor and capacity ratio, CV halted/slow/total counts, halt-distance ratios, CV wait sum/max, expected red arrivals, sibling cues, downstream ratio and halted CV density."],
        ["M1b", "16", "Eq. (8)", "Shared core (9); moving and slow-only CV counts, speed ratio, expected free-flow moving count, 1-hop upstream neighbor conservation queue and 60-s arrival EMA."],
        ["M2", "15", "Eq. (9)", "Downstream CV vehicle/halt/slow/occupancy counts, downstream shockwave and conservation queues, capacity and speed ratios, red/green ages, 300-s arrival EMA, 1-hop downstream neighbor queue, observed exit flag, p_CV."],
    ]
    note = "Note: Shared core (9) comprises red/green ages, green indicator, time since last CV, 60-s/300-s arrival EMAs, p_CV, CV presence flag, and CV occupancy/p_CV. Five raw static-geometry columns (lane length, speed limit, storage capacity, free-flow travel time, downstream lane length) are excluded from residual trees. Full 48-feature inventory appears in Table S5 (ESM)."
    # Single-column width ~ 5040 twips
    tbl = make_commtr_table(headers, rows, [560, 480, 740, 3260], ["left", "center", "center", "left"], sz_half_pt=16)
    return cap, tbl, note


def build_table2() -> tuple[str, etree._Element, str]:
    cap = "Table 2. Held-out closed-loop performance across three unseen target cities at 10% CV (20 seeds, 2,880 main-panel cells)."
    headers = ["Category", "Controller", "Los Angeles (s)", "LA col. (<50%)", "Jinan (s)", "Salt Lake (s)", "3-city wait (s)", "Veh-hours", "Compl. (%)", "Col."]
    rows = [
        ["Full-obs.", "Oracle-MP (full obs.)", "197.66", "0/20 (0%)", "92.95", "17.74", "102.78", "424.04", "91.88", "8"],
        ["ceilings", "Oracle-GP (full obs.)", "200.05", "0/20 (0%)", "90.71", "29.12", "106.63", "424.66", "91.79", "6"],
        ["", "Oracle-SAGP (full obs.)", "213.62", "1/20 (5%)", "92.03", "16.22", "107.29", "425.20", "91.47", "6"],
        ["Analytical", "Cons-SAGP", "353.70", "2/20 (10%)", "139.65", "26.12", "173.16", "499.14", "85.64", "4"],
        ["physics", "MaxRed-Cons-GP", "373.29", "2/20 (10%)", "141.01", "26.79", "180.36", "505.07", "85.44", "2"],
        ["(10% CV)", "Cons-GP", "387.27", "2/20 (10%)", "141.82", "26.79", "185.29", "508.72", "85.17", "0"],
        ["", "Cons-MP", "413.78", "3/20 (15%)", "139.08", "27.91", "193.59", "508.00", "85.06", "2"],
        ["DRL (Coh. A,", "MPLight-CV (16 ep.)", "445.29", "3/10 (30%)", "135.06", "29.90", "203.41", "531.85", "82.68", "2"],
        ["10 seeds)", "Trans-MPLight-CV (2 ep.)", "567.47", "4/10 (40%)", "150.51", "26.04", "248.01", "560.63", "78.71", "1"],
        ["Matched", "Deconf-Dense-LQ (SAGP)", "377.76", "2/20 (10%)", "127.90", "26.66", "177.44", "506.24", "85.20", "2"],
        ["ablations", "Deconf-Dense-LQ (MP)", "441.02", "4/20 (20%)", "128.83", "23.88", "197.91", "516.67", "83.75", "5"],
        ["(10% CV)", "Source-Placebo (SAGP)", "428.58", "4/20 (20%)", "143.31", "28.24", "200.04", "518.89", "84.17", "2"],
        ["", "Source-Placebo (MP)", "430.66", "4/20 (20%)", "141.66", "29.71", "200.67", "516.50", "84.16", "4"],
        ["", "Dense-LQ (SAGP, 53 feat.)", "566.23", "19/20 (95%)", "127.47", "25.05", "239.59", "541.32", "77.05", "5"],
        ["", "Dense-LQ (MP, 53 feat.)", "628.39", "19/20 (95%)", "129.09", "24.81", "260.76", "553.65", "76.07", "1"],
        ["", "Target-Only (FS-30m, MP)", "1,018.75", "20/20 (100%)", "140.52", "26.20", "395.16", "626.16", "71.54", "0"],
        ["", "Target-Only (FS-30m, SAGP)", "1,036.08", "20/20 (100%)", "139.56", "28.61", "401.42", "628.75", "71.16", "0"],
        ["Proposed", "CFCMT-LQ (Zero-Shot, MP)*", "329.36", "1/20 (5%)", "124.84", "24.23", "159.48", "490.62", "86.79", "3"],
        ["CFCMT-LQ", "CFCMT-LQ (FS-60m, MP)", "329.36", "1/20 (5%)", "124.84", "23.78", "159.33", "490.46", "86.81", "3"],
        ["family", "CFCMT-LQ (FS-30m, MP)", "329.36", "1/20 (5%)", "126.08", "24.62", "160.02", "491.44", "86.81", "3"],
        ["(10% CV)", "CFCMT-LQ (Zero-Shot, GP)", "351.23", "2/20 (10%)", "123.94", "36.20", "170.46", "497.43", "85.80", "5"],
        ["", "CFCMT-LQ (FS-30m, GP)", "351.23", "2/20 (10%)", "123.91", "38.65", "171.26", "498.79", "85.73", "5"],
        ["", "CFCMT-LQ (FS-30m, SAGP)", "370.53", "3/20 (15%)", "124.26", "24.23", "173.01", "496.09", "85.55", "4"],
        ["", "CFCMT-LQ (FS-60m, SAGP)", "370.53", "3/20 (15%)", "123.71", "24.87", "173.04", "496.15", "85.56", "5"],
        ["", "CFCMT-LQ (Zero-Shot, SAGP)", "370.53", "3/20 (15%)", "123.71", "24.99", "173.08", "496.15", "85.54", "4"],
    ]
    note = "Note: *Primary zero-shot configuration. Non-DRL rows summarize 120 held-out 1-h runs (20 LA, 60 Jinan, 40 Salt Lake); frozen DRL rows summarize 60 Cohort A runs (10 seeds). LA col. counts seeds with completion < 50%. Col. denotes total collisions; zero vehicle teleports occurred across all 2,880 cells."
    # Full usable width = 12240 - 2*851 = 10538 twips
    widths = [940, 2120, 1020, 1080, 860, 960, 1020, 900, 940, 698]
    aligns = ["left", "left", "right", "center", "right", "right", "right", "right", "right", "right"]
    tbl = make_commtr_table(headers, rows, widths, aligns, sz_half_pt=15, group_separators={3, 7, 9, 17}, keep_together=True)
    return cap, tbl, note


def build_table3() -> tuple[str, etree._Element, str]:
    cap = "Table 3. Pre-registered confirmatory statistical inference (Families 1–2), disjoint replication Cohort B, and exploratory Wilcoxon checks."
    headers = ["Tier", "Comparison (candidate minus baseline)", "Wait diff (s)", "Wait 95% CI", "Holm p", "Veh-h diff", "Veh-h 95% CI", "Holm p", "Status / Wilcoxon"]
    rows = [
        ["Panel A. Confirmatory Family 1: three-city equal-weight arithmetic mean (n = 20 seeds, 100,000 MC block sign-flip)"],
        ["Fam. 1", "CFCMT-LQ (B = 0, MP) vs. Cons-GP", "-25.82", "[-77.65, +21.30]", "1.0000", "-18.10", "[-39.81, +3.67]", "0.5703", "Wilcox. p = 0.0219*"],
        ["", "CFCMT-LQ (B = 0, MP) vs. MaxRed-Cons-GP", "-20.89", "[-68.59, +25.06]", "1.0000", "-14.45", "[-35.73, +7.84]", "0.5703", "Wilcox. p = 0.0219*"],
        ["", "CFCMT-LQ (B = 0, MP) vs. Cons-MP", "-34.12", "[-94.96, +23.48]", "1.0000", "-17.38", "[-43.05, +7.37]", "0.5703", "Wilcox. p = 0.1087"],
        ["", "CFCMT-LQ (B = 0, MP) vs. Cons-SAGP", "-13.68", "[-59.45, +31.03]", "1.0000", "-8.53", "[-31.69, +15.15]", "0.5703", "Wilcox. p = 0.1517"],
        ["", "CFCMT-LQ (B = 0, MP) vs. Dense-LQ (MP)", "-101.29*", "[-131.68, -61.45]", "0.0010*", "-63.04*", "[-81.34, -41.14]", "0.0006*", "Wilcox. p = 0.0041*"],
        ["", "CFCMT-LQ (B = 0, MP) vs. Deconf-Dense (MP)", "-38.44", "[-90.41, +14.47]", "1.0000", "-26.06", "[-51.89, +0.25]", "0.4054", "Wilcox. p = 0.0377*"],
        ["", "CFCMT-LQ (B = 0, MP) vs. Target-Only (MP)", "-235.68*", "[-316.00, -154.08]", "<0.0001*", "-135.54*", "[-167.65, -100.86]", "<0.0001*", "Wilcox. p = 0.0008*"],
        ["", "CFCMT-LQ (B = 0, MP) vs. Source-Placebo (MP)", "-41.20", "[-101.28, +13.62]", "0.9605", "-25.88", "[-53.84, +0.24]", "0.4054", "Wilcox. p = 0.1517"],
        ["Panel B. Confirmatory Family 2: frozen sensor-matched DRL benchmark (Cohort A, n = 10 seeds, exact 2²⁰ sign-flip)"],
        ["Fam. 2", "CFCMT-LQ (B = 0, MP) vs. MPLight-CV (16 ep.)", "-24.16", "[-74.29, +27.10]", "0.7737", "-25.90", "[-51.97, -3.36]", "0.1327", "8/10 3-city wins"],
        ["", "CFCMT-LQ (FS-60m, SAGP) vs. MPLight-CV", "-5.95", "[-46.67, +44.66]", "0.8057", "-18.68", "[-41.66, +4.33]", "0.1583", "6/10 3-city wins"],
        ["Panel C. Pre-registered replication on disjoint seed Cohort B (seeds 11–20, n = 10, exact 2²⁰ sign-flip; 0/10 LA collapses)"],
        ["Coh. B", "CFCMT-LQ (B = 0, MP) vs. Cons-GP", "-10.83*", "[-16.22, -5.77]", "0.0033*", "-13.58", "[-24.11, -3.79]", "0.1265", "Wait sig. (6/8)"],
        ["", "CFCMT-LQ (B = 0, MP) vs. MaxRed-Cons-GP", "-9.10*", "[-13.07, -5.51]", "0.0016*", "-10.14", "[-19.54, -1.63]", "0.1996", "Wait sig."],
        ["", "CFCMT-LQ (B = 0, MP) vs. Cons-MP", "-6.77*", "[-11.03, -3.01]", "0.0097*", "-8.80", "[-16.87, -1.57]", "0.1996", "Wait sig."],
        ["", "CFCMT-LQ (B = 0, MP) vs. Cons-SAGP", "-27.57", "[-73.40, -2.18]", "0.0520", "-18.86", "[-46.47, -1.10]", "0.1996", "Borderline"],
        ["", "CFCMT-LQ (B = 0, MP) vs. Dense-LQ (MP)", "-115.01*", "[-147.01, -87.15]", "0.0015*", "-71.77*", "[-91.30, -53.17]", "0.0009*", "Both sig."],
        ["", "CFCMT-LQ (B = 0, MP) vs. Deconf-Dense (MP)", "-35.48*", "[-84.53, -7.15]", "0.0203*", "-27.23", "[-52.58, -9.32]", "0.0501", "Wait sig."],
        ["", "CFCMT-LQ (B = 0, MP) vs. Target-Only (MP)", "-278.27*", "[-375.74, -186.23]", "0.0003*", "-157.58*", "[-197.05, -118.93]", "<0.0001*", "Both sig."],
        ["", "CFCMT-LQ (B = 0, MP) vs. Source-Placebo (MP)", "-50.88", "[-133.64, -0.09]", "0.1171", "-32.71", "[-76.64, -1.12]", "0.1996", "CI < 0, NS"],
    ]
    note = "Note: Negative differences favor the candidate; * denotes Holm-adjusted p < 0.05. Complete Family 3 (LA superiority/non-inferiority, all NS / NI fail) and Cohort A results appear in Table S3 of the ESM. Exploratory 20-seed per-city Holm sign-flip tests clear p < 0.05 on 8/8 pairs in Jinan (all p = 1.53 × 10⁻⁵) and 6/8 in Salt Lake City."
    widths = [640, 2660, 860, 1460, 760, 840, 1340, 740, 1238]
    aligns = ["left", "left", "right", "center", "right", "right", "center", "right", "left"]
    tbl = make_commtr_table(headers, rows, widths, aligns, sz_half_pt=15, keep_together=True)
    return cap, tbl, note


# ---------------------------------------------------------------------
# 5. Update Page-1 Footer (footer3.xml) with Real Authors & Affiliations
# ---------------------------------------------------------------------
def patch_footer3(footer_xml_bytes: bytes) -> bytes:
    """Replace placeholder author affiliations & corresponding email while preserving CC BY 4.0 & SciOpen logo."""
    root = etree.fromstring(footer_xml_bytes)
    ps = root.findall(f"{W}p")
    # Inspect paragraphs: P0 = affiliations, P1 = corresponding author email, P2+ = Received/CC BY/logo
    # Build clean P0 and P1 matching Calibri 7.5pt (sz=15) style of template
    affil_p = make_text_p(
        [
            ("1", False, False, "superscript"),
            (" School of Traffic and Transportation Engineering, Central South University, Changsha 410075, China.  ", False, False, None),
            ("2", False, False, "superscript"),
            (" Department of Transportation Engineering, School of Ocean and Civil Engineering, Shanghai Jiao Tong University, Shanghai 200240, China.  ", False, False, None),
            ("3", False, False, "superscript"),
            (" Faculty of Information Technology, Monash University Malaysia, Subang Jaya 47500, Malaysia.  ", False, False, None),
            ("#", False, False, "superscript"),
            (" Yifan Zhang and Haoming Li contributed equally to this work.", False, True, None),
        ],
        font="Calibri", sz_half_pt=14, jc="both", space_before=0, space_after=15, line=180,
    )
    # Copy top border from original P0
    orig_pPr = ps[0].find(f"{W}pPr")
    if orig_pPr is not None and orig_pPr.find(f"{W}pBdr") is not None:
        affil_p.find(f"{W}pPr").insert(0, copy.deepcopy(orig_pPr.find(f"{W}pBdr")))

    corr_p = make_text_p(
        [
            ("✉ ", False, False, None),
            ("Corresponding author. E-mail: zhengliang@csu.edu.cn", False, False, None),
        ],
        font="Calibri", sz_half_pt=14, jc="left", space_before=0, space_after=15, line=180,
    )

    root.replace(ps[0], affil_p)
    root.replace(ps[1], corr_p)
    return etree.tostring(root, xml_declaration=True, encoding="UTF-8", standalone="yes")


# ---------------------------------------------------------------------
# 6. Main Assembly into Official COMMTR Template
# ---------------------------------------------------------------------
def main() -> None:
    bib = parse_bibtex(BIB_PATH)
    raw = SRC_MD.read_text(encoding="utf-8")

    # Parse frontmatter & sections
    fm_m = re.match(r"^---\n(.*?)\n---\n(.*)$", raw, re.S)
    assert fm_m, "Missing YAML frontmatter"
    fm_txt, rest = fm_m.group(1), fm_m.group(2)
    title = re.search(r'^title:\s*"(.*)"$', fm_txt, re.M).group(1)
    keywords = re.search(r'^keywords:\s*"(.*)"$', fm_txt, re.M).group(1)

    abs_txt = re.search(r"# ABSTRACT\s+(.*?)\s+# BODY", rest, re.S).group(1).strip()
    body_raw = re.search(r"# BODY\s+(.*?)\s+# BACKMATTER", rest, re.S).group(1).strip()
    back_raw = re.search(r"# BACKMATTER\s+(.*)$", rest, re.S).group(1).strip()

    # Resolve all COMMTR Author-Year citations (with automatic 2019a/b, 2024a/b disambiguation)
    body_resolved, cited_keys, yr_map = resolve_citations(body_raw, bib)
    abs_wc = len(re.findall(r"[A-Za-z0-9\-]+", abs_txt))
    body_wc = len(re.findall(r"[A-Za-z0-9\-]+", re.sub(r"\[(?:FIG|TBL|EQ):[^\]]+\]", " ", body_resolved)))
    rep_m = re.search(r"## Replication and data sharing\s+(.*?)\s+## ", back_raw, re.S)
    rep_wc = len(re.findall(r"[A-Za-z0-9\-/:.\-]+", rep_m.group(1))) if rep_m else 0
    print(f"Abstract words: {abs_wc} (limit <= 250)")
    print(f"Main body words: {body_wc} (limit <= 7,000)")
    print(f"Replication summary words: {rep_wc} (limit <= 100)")
    print(f"Cited references: {len(cited_keys)} (all verified 1-to-1)")
    assert abs_wc <= 250, f"Abstract too long: {abs_wc}"
    assert rep_wc <= 100, f"Replication summary too long: {rep_wc}"
    assert body_wc <= 7000, f"Body exceeds 7000 words: {body_wc}"

    # Parse body blocks into structured items and collect Pandoc batch inputs
    blocks: list[tuple[str, object]] = []
    pandoc_inputs: list[str] = []

    def queue_md(md_str: str) -> int:
        idx = len(pandoc_inputs)
        pandoc_inputs.append(md_str)
        return idx

    for para in [x.strip() for x in re.split(r"\n\s*\n", body_resolved) if x.strip()]:
        if para.startswith("## "):
            blocks.append(("h1", para[3:].strip()))
        elif para.startswith("### "):
            blocks.append(("h2", para[4:].strip()))
        elif para.startswith("[EQ:"):
            m = re.match(r"^\[EQ:(\d+)\]\s*(.+)$", para, re.S)
            eq_num, latex = int(m.group(1)), m.group(2).strip()
            blocks.append(("eq", (eq_num, queue_md(f"$${latex}$$"))))
        elif para.startswith("[FIG:"):
            m = re.match(r"^\[FIG:([^|]+)\|(.+)\]$", para, re.S)
            fname, cap = m.group(1).strip(), m.group(2).strip()
            blocks.append(("fig", (fname, queue_md(f"**{fname.replace('Fig', 'Fig. ')}.** {cap}"))))
        elif para.startswith("[TBL:"):
            m = re.match(r"^\[TBL:([^|]+)\|(.+)\]$", para, re.S)
            tname = m.group(1).strip()
            blocks.append(("tbl", tname))
        else:
            lines = [ln.strip() for ln in para.splitlines() if ln.strip()]
            if re.match(r"^\*\*\(\d+\)\*\*\s+", lines[0]):
                blocks.append(("list_item", queue_md(" ".join(lines))))
            else:
                blocks.append(("p", queue_md(" ".join(lines))))

    # Parse backmatter blocks
    back_blocks: list[tuple[str, object]] = []
    for para in [x.strip() for x in re.split(r"\n\s*\n", back_raw) if x.strip()]:
        if para.startswith("## "):
            back_blocks.append(("bh", para[3:].strip()))
        elif para == "[REFERENCES_AUTO]":
            back_blocks.append(("refs", cited_keys))
        else:
            back_blocks.append(("bp", queue_md(" ".join(para.splitlines()))))

    # Run single Pandoc batch for ALL inline/display OMML math & rich formatting
    print(f"Converting {len(pandoc_inputs)} paragraphs/equations to native Word OMML via Pandoc 3.8.3...")
    converted_ps = batch_pandoc_to_paragraphs(pandoc_inputs)

    # Read official COMMTR template zip into memory
    with zipfile.ZipFile(TPL_DOCX, "r") as zin:
        zip_files = {name: zin.read(name) for name in zin.namelist()}

    # Patch page-1 footer (footer3.xml)
    zip_files["word/footer3.xml"] = patch_footer3(zip_files["word/footer3.xml"])

    # Load document.xml and document.xml.rels
    doc = etree.fromstring(zip_files["word/document.xml"])
    rels = etree.fromstring(zip_files["word/_rels/document.xml.rels"])
    ct = etree.fromstring(zip_files["[Content_Types].xml"])
    body = doc.find(f"{W}body")

    # Preserve exact template banner P[9] (strip ONLY the red warning textbox!)
    banner_p = copy.deepcopy(body[9])
    for r in list(banner_p.findall(f"{W}r")):
        if r.find(f"{{{MC_NS}}}AlternateContent") is not None:
            banner_p.remove(r)

    # Preserve exact template Page-1 sectPr from body[27]
    page1_sectPr = copy.deepcopy(body[27].find(f"{W}pPr").find(f"{W}sectPr"))
    # Ensure continuous transition into 2-col body right after Keywords on Page 1!
    for old_t in page1_sectPr.findall(f"{W}type"):
        page1_sectPr.remove(old_t)

    # Clear entire body and rebuild cleanly
    for ch in list(body):
        body.remove(ch)

    # --- SECTION 1 (Page 1 Top, Single-Column, Official COMMTR Banner + Title + Authors + Abstract + Keywords) ---
    body.append(banner_p)
    body.append(make_text_p([("Research Article", False, False, None)], font="Calibri", sz_half_pt=20, jc="right", space_before=0, space_after=40, line=200, color="1F497D"))
    body.append(make_text_p([(title, True, False, None)], font="Calibri", sz_half_pt=32, jc="left", space_before=20, space_after=80, line=240, color="000000"))
    body.append(make_text_p(
        [
            ("Yifan Zhang", False, False, None), ("1,#", False, False, "superscript"), (", ", False, False, None),
            ("Haoming Li", False, False, None), ("2,#", False, False, "superscript"), (", ", False, False, None),
            ("Liang Zheng", False, False, None), ("1,✉", False, False, "superscript"), (", ", False, False, None),
            ("Qifan Zhang", False, False, None), ("3", False, False, "superscript"),
        ],
        font="Times New Roman", sz_half_pt=21, jc="left", space_before=0, space_after=60, line=220,
    ))
    body.append(make_text_p([("Cite this article: XXX", True, False, None)], font="Calibri", sz_half_pt=18, jc="left", space_before=0, space_after=80, line=200, color="8064A2"))
    body.append(make_text_p(
        [("ABSTRACT: ", True, False, None), (abs_txt, False, False, None)],
        font="Times New Roman", sz_half_pt=17, jc="both", space_before=20, space_after=60, line=205,
    ))
    body.append(make_text_p(
        [("KEYWORDS: ", True, False, None), (keywords, False, False, None)],
        font="Times New Roman", sz_half_pt=17, jc="both", space_before=0, space_after=80, line=205,
    ))

    # End Page-1 single-column front matter with official sectPr (page-1 footer3.xml + header2.xml)
    p_s1 = etree.Element(f"{W}p")
    pPr_s1 = etree.SubElement(p_s1, f"{W}pPr")
    sp_s1 = etree.SubElement(pPr_s1, f"{W}spacing")
    sp_s1.set(f"{W}before", "0")
    sp_s1.set(f"{W}after", "40")
    sp_s1.set(f"{W}line", "20")
    sp_s1.set(f"{W}lineRule", "exact")
    pPr_s1.append(page1_sectPr)
    body.append(p_s1)

    # Register embedded figure PNGs into rels & zip_files
    fig_rids: dict[str, str] = {}
    existing_ids = [int(el.get("Id")[3:]) for el in rels if el.get("Id", "").startswith("rId")]
    next_rid = max(existing_ids) + 1
    next_docpr = 700
    for fnum in range(1, 6):
        fname = f"Fig{fnum}"
        img_src = FIG_DIR / f"{fname}.png"
        assert img_src.is_file(), f"Missing {img_src}"
        target = f"media/commtr_{fname}.png"
        zip_files[f"word/{target}"] = img_src.read_bytes()
        rid = f"rId{next_rid}"
        next_rid += 1
        rel_el = etree.SubElement(rels, "{http://schemas.openxmlformats.org/package/2006/relationships}Relationship")
        rel_el.set("Id", rid)
        rel_el.set("Type", "http://schemas.openxmlformats.org/officeDocument/2006/relationships/image")
        rel_el.set("Target", target)
        fig_rids[fname] = rid

    # Ensure png extension is registered in [Content_Types].xml
    ct_exts = {e.get("Extension") for e in ct if e.tag.endswith("Default")}
    if "png" not in ct_exts:
        d = etree.SubElement(ct, "{http://schemas.openxmlformats.org/package/2006/content-types}Default")
        d.set("Extension", "png")
        d.set("ContentType", "image/png")

    # Helper to emit full-width item cleanly by toggling 2-col -> 1-col continuous -> 2-col continuous
    def emit_full_width(elements: list[etree._Element]):
        # Close current 2-col section
        body.append(make_continuous_sect_p(num_cols=2))
        for el in elements:
            body.append(el)
        # Close 1-col full-width section and resume 2-col
        body.append(make_continuous_sect_p(num_cols=1))

    # --- SECTION 2+: TWO-COLUMN BODY ---
    first_para_after_heading = False
    for btype, bval in blocks:
        if btype == "h1":
            body.append(make_text_p([(bval, True, False, None)], font="Times New Roman", sz_half_pt=20, jc="left", space_before=100, space_after=40, line=210, keep_next=True))
            first_para_after_heading = True
        elif btype == "h2":
            body.append(make_text_p([(bval, True, False, None)], font="Times New Roman", sz_half_pt=18, jc="left", space_before=70, space_after=30, line=205, keep_next=True))
            first_para_after_heading = True
        elif btype == "p":
            indent = 0 if first_para_after_heading else 220
            body.append(style_pandoc_p(converted_ps[bval], font="Times New Roman", sz_half_pt=17, jc="both", space_before=0, space_after=30, line=202, first_line=indent))
            first_para_after_heading = False
        elif btype == "list_item":
            body.append(style_pandoc_p(converted_ps[bval], font="Times New Roman", sz_half_pt=17, jc="both", space_before=0, space_after=25, line=202, left_indent=240, hanging=240))
            first_para_after_heading = False
        elif btype == "eq":
            eq_num, pidx = bval
            body.append(make_equation_table(converted_ps[pidx], eq_num, col_width_twips=5040))
            first_para_after_heading = False
        elif btype == "fig":
            fname, cap_idx = bval
            img_src = FIG_DIR / f"{fname}.png"
            # Compact full-width sizing for crisp 10-page fit with zero table splits
            w_map = {"Fig1": 13.6, "Fig2": 13.8, "Fig3": 15.0, "Fig4": 14.0, "Fig5": 13.6}
            img_p = make_image_p(fig_rids[fname], img_src, w_map[fname], next_docpr)
            next_docpr += 1
            cap_p = style_pandoc_p(converted_ps[cap_idx], font="Times New Roman", sz_half_pt=16, jc="both", space_before=15, space_after=50, line=195)
            emit_full_width([img_p, cap_p])
            first_para_after_heading = False
        elif btype == "tbl":
            if bval == "Table1":
                cap, tbl, note = build_table1()
                body.append(make_text_p([(cap, False, False, None)], font="Times New Roman", sz_half_pt=16, jc="left", space_before=50, space_after=20, line=195, keep_next=True))
                body.append(tbl)
                body.append(make_text_p([(note, False, False, None)], font="Times New Roman", sz_half_pt=14, jc="both", space_before=15, space_after=50, line=185))
            elif bval == "Table2":
                cap, tbl, note = build_table2()
                emit_full_width([
                    make_text_p([(cap, False, False, None)], font="Times New Roman", sz_half_pt=16, jc="left", space_before=40, space_after=20, line=195, keep_next=True),
                    tbl,
                    make_text_p([(note, False, False, None)], font="Times New Roman", sz_half_pt=14, jc="both", space_before=15, space_after=45, line=185),
                ])
            elif bval == "Table3":
                cap, tbl, note = build_table3()
                emit_full_width([
                    make_text_p([(cap, False, False, None)], font="Times New Roman", sz_half_pt=16, jc="left", space_before=40, space_after=20, line=195, keep_next=True),
                    tbl,
                    make_text_p([(note, False, False, None)], font="Times New Roman", sz_half_pt=14, jc="both", space_before=15, space_after=45, line=185),
                ])
            first_para_after_heading = False

    # --- MANDATORY BACK MATTER (2-COLUMN) ---
    cur_bh = ""
    for btype, bval in back_blocks:
        if btype == "bh":
            cur_bh = bval
            body.append(make_text_p([(bval, True, False, None)], font="Times New Roman", sz_half_pt=18, jc="left", space_before=70, space_after=22, line=200, keep_next=True))
        elif btype == "bp":
            jc_use = "left" if "Replication" in cur_bh or "Supplementary" in cur_bh else "both"
            body.append(style_pandoc_p(converted_ps[bval], font="Times New Roman", sz_half_pt=16, jc=jc_use, space_before=0, space_after=22, line=188))
        elif btype == "refs":
            for k in bval:
                segs = format_commtr_reference(bib[k], yr_map[k])
                runs = [(t, False, it, None) for t, it in segs]
                body.append(make_text_p(runs, font="Times New Roman", sz_half_pt=15, jc="both", space_before=0, space_after=14, line=180, left_indent=240, hanging=240))

    # Final body sectPr (2-column, matching template odd/even headers + footers)
    final_sectPr = etree.Element(f"{W}sectPr")
    for tag, tp, rid in [(f"{W}headerReference", "even", "rId10"),
                         (f"{W}headerReference", "default", "rId20"),
                         (f"{W}footerReference", "even", "rId21"),
                         (f"{W}footerReference", "default", "rId22")]:
        el = etree.SubElement(final_sectPr, tag)
        el.set(f"{W}type", tp)
        el.set(f"{R}id", rid)
    tp_el = etree.SubElement(final_sectPr, f"{W}type")
    tp_el.set(f"{W}val", "continuous")
    pgSz = etree.SubElement(final_sectPr, f"{W}pgSz")
    pgSz.set(f"{W}w", "12240")
    pgSz.set(f"{W}h", "16160")
    pgMar = etree.SubElement(final_sectPr, f"{W}pgMar")
    pgMar.set(f"{W}top", "737")
    pgMar.set(f"{W}right", "851")
    pgMar.set(f"{W}bottom", "737")
    pgMar.set(f"{W}left", "851")
    pgMar.set(f"{W}header", "567")
    pgMar.set(f"{W}footer", "851")
    pgMar.set(f"{W}gutter", "0")
    cols = etree.SubElement(final_sectPr, f"{W}cols")
    cols.set(f"{W}num", "2")
    cols.set(f"{W}space", "440")
    body.append(final_sectPr)

    # Serialize modified XMLs and write final .docx
    zip_files["word/document.xml"] = etree.tostring(doc, xml_declaration=True, encoding="UTF-8", standalone="yes")
    zip_files["word/_rels/document.xml.rels"] = etree.tostring(rels, xml_declaration=True, encoding="UTF-8", standalone="yes")
    zip_files["[Content_Types].xml"] = etree.tostring(ct, xml_declaration=True, encoding="UTF-8", standalone="yes")

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(OUT_DOCX, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        for name, data in zip_files.items():
            zout.writestr(name, data)

    print(f"SUCCESS: Wrote {OUT_DOCX} ({OUT_DOCX.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
