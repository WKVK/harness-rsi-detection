"""Render the paginated Markdown source. Optional, requires reportlab and YaHei."""
import os
from pathlib import Path
import re
from xml.sax.saxutils import escape

from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.pdfgen.canvas import Canvas
from reportlab.platypus import Paragraph, Image, Table, TableStyle

DOC = Path(__file__).resolve().parent
FONT = Path(os.environ.get("RSI_FONTS", "C:/Windows/Fonts"))
for face, file in [("Regular", "msyh.ttc"), ("Bold", "msyhbd.ttc")]:
    pdfmetrics.registerFont(TTFont(face, str(FONT/file), subfontIndex=0))
pdfmetrics.registerFontFamily("Regular", normal="Regular", bold="Bold")
W, H = A4
M, WIDTH = 46, W-92
ink, accent, navy = "#26394C", "#007568", "#123052"


def para(raw, size=11, lead=18.5, color=ink, bold=False):
    s = escape(raw)
    s = re.sub(r"\[(.+?)\]\((https?://[^)]*)\)", r'<a href="\2" color="#066B91">\1</a>', s)
    s = re.sub(r"\*\*(.*?)\*\*", r"<b>\1</b>", s)
    s = re.sub(r"\x60([^\x60]*)\x60", r'<font color="#076962">\1</font>', s)
    return Paragraph(s, ParagraphStyle("t", fontName="Bold" if bold else "Regular",
                                     fontSize=size, leading=lead, textColor=HexColor(color),
                                     wordWrap="CJK", splitLongWords=True))


def table(rows, widths):
    grid = []
    for i, row in enumerate(rows):
        grid.append([para(v, 9.6, 14.5, "#FFFFFF" if i == 0 else ink, not i) for v in row])
    box = Table(grid, colWidths=[WIDTH*w/sum(widths) for w in widths])
    box.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), HexColor(navy)),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [HexColor("#EFF5F8"), HexColor("#FAFCFD")]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 6), ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 4), ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    return box


def render():
    pages = (DOC / "report.md").read_text(encoding="utf8").split("<!-- page -->")
    dest = DOC.parent / "output/pdf"
    dest.mkdir(exist_ok=True, parents=True)
    pdf = Canvas(str(dest / "Harness-RSI.pdf"), pagesize=A4, invariant=1)
    pdf.setTitle("冻结 YOLOv8n 的推理策略优化 | Harness-RSI 课程实验")
    for idx, part in enumerate(pages, 1):
        pdf.setFillColor(HexColor(accent))
        pdf.rect(M, H-36, 18, 4, fill=1, stroke=0)
        pdf.setFont("Bold", 9)
        pdf.drawString(M+25, H-37, "HARNESS-RSI    /    OBJECT DETECTION")
        pdf.setFillColor(HexColor(navy))
        pdf.drawRightString(W-M, H-37, "递归自我改进   ·   课程实验")
        pdf.setStrokeColor(HexColor("#C2D2DB"))
        pdf.line(M, 47, W-M, 47)
        pdf.setFont("Regular", 8.5)
        pdf.drawString(M, 30, "COCO val2017   /   YOLOv8n   /   Qwen2.5-0.5B-Instruct")
        pdf.drawRightString(W-M, 30, f"{idx:02d}    /    {len(pages):02d}")
        y = H-61

        def put(item, gap=7, pad=0):
            nonlocal y
            _, height = item.wrap(WIDTH-2*pad, H)
            y -= height
            item.drawOn(pdf, M+pad, y)
            y -= gap

        lines = [line.strip() for line in part.strip().splitlines() if line.strip()]
        i = 0
        while i < len(lines):
            line = lines[i]
            i += 1
            if line.startswith("# "):
                put(para(line[2:], 24, 36, navy, True), 12)
            elif line.startswith("## "):
                put(para(line[3:], 18, 28, navy, True), 10)
            elif line.startswith("### "):
                y -= 4
                put(para(line[4:], 12.5, 19, accent, True), 5)
            elif line.startswith("> "):
                y -= 2
                item = para(line[2:], 11, 18.5, navy)
                _, height = item.wrap(WIDTH-24, H)
                pdf.setFillColor(HexColor("#E6F4F1"))
                pdf.rect(M, y-height-18, WIDTH, height+18, fill=1, stroke=0)
                pdf.setFillColor(HexColor(accent))
                pdf.rect(M, y-height-18, 2, height+18, fill=1, stroke=0)
                y -= 8
                put(item, 19, 12)
            elif line.startswith("<!-- widths"):
                widths = list(map(int, re.findall(r"\d+", line)))
                rows = []
                while i < len(lines) and lines[i].startswith("|"):
                    row = [v.strip() for v in lines[i].strip("|").split("|")]
                    if not row[0].startswith("---"):
                        if len(row) != len(widths):
                            raise ValueError(row)
                        rows.append(row)
                    i += 1
                put(table(rows, widths), 10)
            elif line.startswith("!["):
                pic = Image(str(DOC / line.split("](")[-1][:-1]))
                pic.drawHeight *= WIDTH / pic.drawWidth
                pic.drawWidth = WIDTH
                put(pic, 4)
            elif line.startswith("*") and line.endswith("*") and not line.startswith("**"):
                put(para(line[1:-1], 9, 14, "#475F73"), 6)
            else:
                put(para(line))
        print("page", idx, "spare space", round(y-50))
        if y < 48:
            raise ValueError(f"Page {idx} exceeds print area by {48-y:.1f} pt")
        pdf.showPage()
    pdf.save()


if __name__ == "__main__":
    render()
