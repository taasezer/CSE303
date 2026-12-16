"""Build IEEE two-column DOCX and PDF academic project reports from verified results.

Generates:
  - paper/CSE303_Project_Report_IEEE.docx (python-docx IEEE two-column styled report)
  - paper/CSE303_Project_Report_IEEE.pdf  (Word COM export for exact DOCX fidelity,
    with ReportLab two-column BaseDocTemplate/Frame fallback)
  - scratch/pdf_pages/page_*.png (rendered via PyMuPDF for visual inspection)

Usage:
    .venv\\Scripts\\python.exe -m src.build_reports
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import subprocess
import sys
import zipfile
from pathlib import Path
from typing import Any

import pymupdf
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_TAB_ALIGNMENT
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn
from docx.shared import Inches, Pt, RGBColor
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    FrameBreak,
    Image as RLImage,
    NextPageTemplate,
    PageTemplate,
    Paragraph,
    Spacer,
    Table as RLTable,
    TableStyle as RLTableStyle,
)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PAPER_DIR = PROJECT_ROOT / "paper"
FIGURES_DIR = PAPER_DIR / "figures"
RESULTS_DIR = PROJECT_ROOT / "results"
SUMMARY_DIR = RESULTS_DIR / "summary_tables"
DOCX_PATH = PAPER_DIR / "CSE303_Project_Report_IEEE.docx"
PDF_PATH = PAPER_DIR / "CSE303_Project_Report_IEEE.pdf"
OVERLEAF_ZIP_PATH = PAPER_DIR / "overleaf_bundle.zip"


# ---------------------------------------------------------------------------
# Data loaders (single source of truth from results/)
# ---------------------------------------------------------------------------

def load_environment() -> dict[str, Any]:
    with (RESULTS_DIR / "environment.json").open("r", encoding="utf-8") as f:
        return json.load(f)


def load_csv_rows(path: Path) -> list[dict[str, str]]:
    with path.open("r", encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def get_summary_lookup() -> dict[tuple[str, int], dict[str, float]]:
    rows = load_csv_rows(SUMMARY_DIR / "all_conditions_summary.csv")
    lookup: dict[tuple[str, int], dict[str, float]] = {}
    for row in rows:
        model = row["model"]
        n = int(float(row["subset_size"]))
        parsed: dict[str, float] = {}
        for k, v in row.items():
            if k in ("model",):
                continue
            try:
                parsed[k] = float(v)
            except (ValueError, TypeError):
                pass
        lookup[(model, n)] = parsed
    return lookup


def fmt_ms(d: dict[str, float], key: str, digits: int = 2, scale: float = 1.0) -> str:
    m = d[f"{key}_mean"] * scale
    s = d[f"{key}_std"] * scale
    return f"{m:.{digits}f} \u00b1 {s:.{digits}f}"


# Verified IEEE numeric references in exact order of first citation appearance
IEEE_REFERENCES: list[str] = [
    '[1] E. Strubell, A. Ganesh, and A. McCallum, "Energy and Policy Considerations for Deep Learning in NLP," in Proc. 57th Annu. Meeting Assoc. Comput. Linguistics (ACL), Florence, Italy, Jul. 2019, pp. 3645\u20133650, doi: 10.18653/v1/P19-1355.',
    '[2] R. Schwartz, J. Dodge, N. A. Smith, and O. Etzioni, "Green AI," Commun. ACM, vol. 63, no. 12, pp. 54\u201363, Dec. 2020, doi: 10.1145/3381831.',
    '[3] P. Henderson, J. Hu, J. Romoff, E. Brunskill, D. Jurafsky, and J. Pineau, "Towards the Systematic Reporting of the Energy and Carbon Footprints of Machine Learning," J. Mach. Learn. Res., vol. 21, no. 248, pp. 1\u201343, 2020.',
    '[4] T. Saray \u00c7etinkaya and A. Sertba\u015f, "Derin \u00d6\u011frenme Algoritmalar\u0131n\u0131n GPU ve CPU Donan\u0131m Mimarileri \u00dczerinde Uygulanmas\u0131 ve Performans Analizi: Deneysel Ara\u015ft\u0131rma (Application of Deep Learning Algorithms to GPU and CPU Hardware Architectures and Performance Analysis: Experimental Research)," Avrupa Bilim ve Teknoloji Dergisi, no. 33, pp. 10\u201319, Jan. 2022, doi: 10.31590/ejosat.937936.',
    '[5] A. C. Iyer, N. Akshatha, and B. Suma, "Green AI: A Comprehensive Framework for Energy-, Latency-, Memory-, and Carbon-Efficient Deep Learning Model Optimization," IEEE Access, vol. 14, pp. 110919\u2013110939, Jul. 2026, doi: 10.1109/ACCESS.2026.3714889.',
    '[6] D. Akp\u0131nar, \u00dc. B. \u0130nce, O. Ilg\u0131n, and N. G\u00f6z\u00fcv\u00e2\u010f\u0131k, "B\u00f6l ve Y\u00f6net Algoritmalar\u0131n\u0131n Enerji T\u00fcketimi ve Karbon Emisyonu A\u00e7\u0131s\u0131ndan Kar\u015f\u0131la\u015ft\u0131rmal\u0131 Analizi (A Comparative Analysis of Divide-and-Conquer Algorithms in Terms of Energy Consumption and Carbon Emissions)," Akdeniz M\u00fchendislik Dergisi, no. 2026-04, Oct. 2026. [Online]. Available: https://izlik.org/JA45NX79ZU',
    '[7] A. Krizhevsky, "Learning Multiple Layers of Features from Tiny Images," Univ. Toronto, Toronto, ON, Canada, Tech. Rep. TR-2009, Apr. 2009.',
    '[8] K. He, X. Zhang, S. Ren, and J. Sun, "Deep Residual Learning for Image Recognition," in Proc. IEEE Conf. Comput. Vis. Pattern Recognit. (CVPR), Las Vegas, NV, USA, Jun. 2016, pp. 770\u2013778, doi: 10.1109/CVPR.2016.90.',
    '[9] A. Lacoste, A. Luccioni, V. Schmidt, and T. Dandres, "Quantifying the Carbon Emissions of Machine Learning," arXiv:1910.09700, 2019.',
    '[10] L. F. W. Anthony, B. Kanding, and R. Selvan, "Carbontracker: Tracking and Predicting the Carbon Footprint of Training Deep Learning Models," arXiv:2007.03051, 2020.',
    '[11] D. Patterson et al., "Carbon Emissions and Large Neural Network Training," arXiv:2104.10350, 2021.',
    '[12] B. Courty et al., "MLCO2/codecarbon: v2.4.1," Zenodo, May 2024, doi: 10.5281/zenodo.11171501.',
    '[13] Z. Zhang and J. Li, "A Review of Artificial Intelligence in Embedded Systems," Micromachines, vol. 14, no. 5, p. 897, Apr. 2023, doi: 10.3390/mi14050897.',
    '[14] K. Penev, A. Gegov, O. Isiaq, and R. Jafari, "Energy Efficiency Evaluation of Artificial Intelligence Algorithms," Electronics, vol. 13, no. 19, p. 3836, Sep. 2024, doi: 10.3390/electronics13193836.',
    '[15] J.-R. Yu et al., "Energy Efficiency of Inference Algorithms for Clinical Laboratory Data Sets: Green Artificial Intelligence Study," J. Med. Internet Res., vol. 24, no. 1, p. e28036, Jan. 2022, doi: 10.2196/28036.',
    '[16] B. Ko\u00e7 and D. \u00c7etinta\u015f, "Sustainability-Aware Evaluating of Turkish Sentiment Analysis: Performance, Efficiency of BERTurk, DistilBERTurk, and ConvBERTurk on Humir," Malatya Turgut Ozal Univ. J. Eng. Nat. Sci., vol. 6, no. 2, pp. 54\u201361, Dec. 2025, doi: 10.46572/naturengs.1776538.',
]
# Fix Akpinar surname spelling cleanly
IEEE_REFERENCES[5] = (
    '[6] D. Akp\u0131nar, \u00dc. B. \u0130nce, O. Ilg\u0131n, and N. G\u00f6z\u00fca\u00e7\u0131k, '
    '"B\u00f6l ve Y\u00f6net Algoritmalar\u0131n\u0131n Enerji T\u00fcketimi ve Karbon Emisyonu '
    'A\u00e7\u0131s\u0131ndan Kar\u015f\u0131la\u015ft\u0131rmal\u0131 Analizi '
    '(A Comparative Analysis of Divide-and-Conquer Algorithms in Terms of Energy '
    'Consumption and Carbon Emissions)," Akdeniz M\u00fchendislik Dergisi, '
    'no. 2026-04, Oct. 2026. [Online]. Available: https://izlik.org/JA45NX79ZU'
)


# ---------------------------------------------------------------------------
# XML / python-docx helpers for crisp IEEE formatting
# ---------------------------------------------------------------------------

def set_section_columns(section: Any, cols: int = 2, space_pt: int = 18) -> None:
    """Configure page size, IEEE margins, and column count on a docx section."""
    section.page_width = Inches(8.5)
    section.page_height = Inches(11.0)
    section.top_margin = Inches(0.68)
    section.bottom_margin = Inches(0.72)
    section.left_margin = Inches(0.60)
    section.right_margin = Inches(0.60)
    sect_pr = section._sectPr
    cols_elem = sect_pr.find(qn("w:cols"))
    if cols_elem is None:
        cols_elem = OxmlElement("w:cols")
        sect_pr.append(cols_elem)
    cols_elem.set(qn("w:num"), str(cols))
    cols_elem.set(qn("w:space"), str(space_pt * 20))  # twips


def add_continuous_section(doc: Document, cols: int) -> Any:
    sec = doc.add_section(WD_SECTION.CONTINUOUS)
    set_section_columns(sec, cols=cols)
    return sec


def configure_styles(doc: Document) -> None:
    normal = doc.styles["Normal"]
    normal.font.name = "Times New Roman"
    normal.font.size = Pt(9.0)
    normal.font.color.rgb = RGBColor(0x00, 0x00, 0x00)
    normal.paragraph_format.space_before = Pt(0)
    normal.paragraph_format.space_after = Pt(2.2)
    normal.paragraph_format.line_spacing = 1.04


def add_run_styled(
    para: Any,
    text: str,
    size: float = 9.0,
    bold: bool = False,
    italic: bool = False,
    font_name: str = "Times New Roman",
) -> Any:
    run = para.add_run(text)
    run.font.name = font_name
    run.font.size = Pt(size)
    run.bold = bold
    run.italic = italic
    return run


def add_body_para(doc: Document, text: str, indent: bool = True, space_after: float = 2.2) -> Any:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(space_after)
    p.paragraph_format.line_spacing = 1.04
    if indent:
        p.paragraph_format.first_line_indent = Inches(0.15)
    add_run_styled(p, text, size=9.0)
    return p


def add_bullet_para(doc: Document, label: str, text: str) -> Any:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p.paragraph_format.left_indent = Inches(0.18)
    p.paragraph_format.first_line_indent = Inches(-0.12)
    p.paragraph_format.space_before = Pt(0)
    p.paragraph_format.space_after = Pt(2.0)
    p.paragraph_format.line_spacing = 1.03
    add_run_styled(p, "\u2022 ", size=9.0, bold=True)
    if label:
        add_run_styled(p, label + " ", size=9.0, bold=True)
    add_run_styled(p, text, size=9.0)
    return p


def add_ieee_section(doc: Document, roman: str, title: str) -> Any:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    add_run_styled(p, f"{roman}. {title.upper()}", size=10.0, bold=True)
    return p


def add_ieee_subsection(doc: Document, letter: str, title: str) -> Any:
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    p.paragraph_format.space_before = Pt(6)
    p.paragraph_format.space_after = Pt(2.5)
    p.paragraph_format.keep_with_next = True
    add_run_styled(p, f"{letter}. {title}", size=9.5, bold=True, italic=True)
    return p


def add_equation(doc: Document, eq_text: str, eq_num: int, col_width_in: float = 3.5, font_size: float = 8.5) -> Any:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(2.5)
    p.paragraph_format.space_after = Pt(2.5)
    p.paragraph_format.tab_stops.add_tab_stop(Inches(col_width_in * 0.45), WD_TAB_ALIGNMENT.CENTER)
    p.paragraph_format.tab_stops.add_tab_stop(Inches(col_width_in), WD_TAB_ALIGNMENT.RIGHT)
    add_run_styled(p, f"\t{eq_text}\t({eq_num})", size=font_size, italic=True, font_name="Cambria Math")
    return p


def set_table_booktabs(table: Any, header_rows: int = 1) -> None:
    """Apply clean IEEE/booktabs top, mid, and bottom horizontal borders without vertical lines."""
    tbl_pr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="8" w:space="0" w:color="000000"/>'
        '<w:bottom w:val="single" w:sz="8" w:space="0" w:color="000000"/>'
        '<w:left w:val="none"/><w:right w:val="none"/>'
        '<w:insideH w:val="none"/><w:insideV w:val="none"/>'
        '</w:tblBorders>'
    )
    existing = tbl_pr.find(qn("w:tblBorders"))
    if existing is not None:
        tbl_pr.remove(existing)
    tbl_pr.append(borders)

    # Bottom border on header row + subtle shading
    for r_idx, row in enumerate(table.rows):
        tr_pr = row._tr.get_or_add_trPr()
        tr_pr.append(OxmlElement("w:cantSplit"))
        if r_idx < header_rows:
            tr_pr.append(OxmlElement("w:tblHeader"))
        for cell in row.cells:
            cell.vertical_alignment = WD_TABLE_ALIGNMENT.CENTER if hasattr(WD_TABLE_ALIGNMENT, "CENTER") else WD_ALIGN_VERTICAL.CENTER
            tc_pr = cell._tc.get_or_add_tcPr()
            # Cell padding
            tc_mar = parse_xml(
                f'<w:tcMar {nsdecls("w")}>'
                '<w:top w:w="20" w:type="dxa"/>'
                '<w:bottom w:w="20" w:type="dxa"/>'
                '<w:left w:w="36" w:type="dxa"/>'
                '<w:right w:w="36" w:type="dxa"/>'
                '</w:tcMar>'
            )
            tc_pr.append(tc_mar)
            if r_idx == header_rows - 1:
                tc_borders = parse_xml(
                    f'<w:tcBorders {nsdecls("w")}>'
                    '<w:bottom w:val="single" w:sz="6" w:space="0" w:color="000000"/>'
                    '</w:tcBorders>'
                )
                tc_pr.append(tc_borders)
                shd = parse_xml(f'<w:shd {nsdecls("w")} w:fill="F2F4F8"/>')
                tc_pr.append(shd)


def add_ieee_table(
    doc: Document,
    caption: str,
    headers: list[str],
    rows: list[list[str]],
    col_widths_in: list[float],
    font_size: float = 7.5,
) -> None:
    cap = doc.add_paragraph()
    cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    cap.paragraph_format.space_before = Pt(5)
    cap.paragraph_format.space_after = Pt(2.5)
    cap.paragraph_format.keep_with_next = True
    add_run_styled(cap, caption, size=8.0, bold=True)

    tbl = doc.add_table(rows=1 + len(rows), cols=len(headers))
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    tbl.autofit = False

    for c_idx, h in enumerate(headers):
        cell = tbl.rows[0].cells[c_idx]
        cell.width = Inches(col_widths_in[c_idx])
        p = cell.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT if c_idx == 0 else WD_ALIGN_PARAGRAPH.RIGHT
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        add_run_styled(p, h, size=font_size, bold=True)

    for r_idx, row_vals in enumerate(rows):
        for c_idx, val in enumerate(row_vals):
            cell = tbl.rows[r_idx + 1].cells[c_idx]
            cell.width = Inches(col_widths_in[c_idx])
            p = cell.paragraphs[0]
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if c_idx == 0 else WD_ALIGN_PARAGRAPH.RIGHT
            p.paragraph_format.space_before = Pt(0)
            p.paragraph_format.space_after = Pt(0)
            add_run_styled(p, val, size=font_size, bold=(c_idx == 0 and r_idx == -1))

    set_table_booktabs(tbl, header_rows=1)
    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_before = Pt(0)
    spacer.paragraph_format.space_after = Pt(3)


def add_ieee_figure(doc: Document, img_path: Path, caption: str, width_in: float) -> None:
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(4)
    p_img.paragraph_format.space_after = Pt(2)
    p_img.paragraph_format.keep_with_next = True
    run = p_img.add_run()
    run.add_picture(str(img_path), width=Inches(width_in))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p_cap.paragraph_format.space_before = Pt(0)
    p_cap.paragraph_format.space_after = Pt(5)
    add_run_styled(p_cap, caption, size=8.0, italic=False)


# ---------------------------------------------------------------------------
# Main DOCX builder
# ---------------------------------------------------------------------------

def build_docx(
    env: dict[str, Any],
    summary: dict[tuple[str, int], dict[str, float]],
    scaling_fits: list[dict[str, str]],
    stat_tests: list[dict[str, str]],
    amp_summary: list[dict[str, str]],
    cpu_gpu_summary: list[dict[str, str]],
) -> Path:
    doc = Document()
    configure_styles(doc)

    # Section 0: 1-column Title + Author Header
    set_section_columns(doc.sections[0], cols=1)

    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_before = Pt(0)
    p_title.paragraph_format.space_after = Pt(6)
    add_run_styled(
        p_title,
        "Empirical Complexity Analysis of Time, Memory, Energy, and Predictive Performance Across Deep Learning Architectures on CIFAR-10",
        size=19.0,
        bold=True,
    )

    p_auth = doc.add_paragraph()
    p_auth.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_auth.paragraph_format.space_before = Pt(0)
    p_auth.paragraph_format.space_after = Pt(2)
    add_run_styled(
        p_auth,
        "Taha Sezer\u00b9, Yunus Emre Say\u0131n\u00b9, Levent Memi\u015f\u00b9, Ahmet \u00c7erkezo\u011flu\u00b9, and Ahmed Ferid Hotalak\u00b9",
        size=10.5,
        bold=False,
    )

    p_aff = doc.add_paragraph()
    p_aff.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_aff.paragraph_format.space_before = Pt(0)
    p_aff.paragraph_format.space_after = Pt(8)
    add_run_styled(
        p_aff,
        "\u00b9Department of Computer Engineering, Istanbul Health and Technology University, Istanbul, T\u00fcrkiye\n"
        "Email: {taha.sezer, yunus.sayin, levent.memis, ahmet.cerkezoglu, ahmet.hotalak}@istun.edu.tr",
        size=8.5,
        italic=True,
    )

    # Switch to 2-column IEEE layout
    add_continuous_section(doc, cols=2)

    # Abstract & Index Terms
    m50 = summary[("MediumCNN", 50000)]
    d50 = summary[("DeepCNN", 50000)]
    s50 = summary[("SmallCNN", 50000)]
    mlp50 = summary[("MLP", 50000)]

    p_abs = doc.add_paragraph()
    p_abs.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p_abs.paragraph_format.space_after = Pt(3)
    p_abs.paragraph_format.line_spacing = 1.05
    add_run_styled(p_abs, "Abstract\u2014", size=8.5, bold=True, italic=True)
    add_run_styled(
        p_abs,
        f"Deep learning evaluation traditionally prioritizes predictive accuracy while overlooking computational, memory, and energy budgets that determine practical deployability and environmental sustainability. Guided by Green AI principles, we present a controlled, multi-dimensional empirical complexity analysis of four distinct neural architectures\u2014Multi-Layer Perceptron (MLP), SmallCNN, MediumCNN, and DeepCNN (ResNetCIFAR)\u2014on the CIFAR-10 image classification benchmark. Across five stratified training dataset sizes (n \u2208 {{5,000, 10,000, 20,000, 35,000, 50,000}}) and five deterministic random seeds (100 total runs) executed on an NVIDIA RTX 4050 Laptop GPU, we separately profile training and 10\u00d7 repeated inference for wall-clock time, host RAM, PyTorch/NVML GPU VRAM, continuous 30 ms NVML GPU power integration (E_NVML), and CodeCarbon system energy and CO2e emissions. Our results reveal strong divergence between parameter counts and physical cost: although MLP stores 84.9\u00d7 more parameters than SmallCNN (1.71M vs. 20.1k), SmallCNN consumes 3.50\u00d7 higher training GPU energy ({s50['train_energy_nvml_j_mean']:.1f} J vs. {mlp50['train_energy_nvml_j_mean']:.1f} J) due to spatial weight reuse and higher GPU utilization (50.2% vs. 34.5%). Across models at n = 50,000, total FLOPs strongly predicts training energy (R\u00b2 = 0.9458) and inference energy (R\u00b2 = 0.9948), whereas parameter count correlates weakly (R\u00b2 = 0.3525 and 0.1946). Furthermore, MediumCNN achieves the highest test accuracy ({fmt_ms(m50, 'test_accuracy_pct')}%) while Pareto-dominating the 2.43\u00d7 larger DeepCNN ({fmt_ms(d50, 'test_accuracy_pct')}%) in accuracy, training energy ({m50['train_energy_nvml_j_mean']:.1f} J vs. {d50['train_energy_nvml_j_mean']:.1f} J), and peak VRAM ({m50['train_peak_vram_allocated_mb_mean']:.1f} MB vs. {d50['train_peak_vram_allocated_mb_mean']:.1f} MB). Continuous trapezoidal NVML integration closely validates the physical identity E = P_avg \u00b7 T (R\u00b2 = 0.99999, mean error \u2264 0.22%), while training incurs 126.7\u00d7\u2013230.4\u00d7 higher GPU energy than a 10,000-image inference pass. Paired 5-seed significance testing confirms MediumCNN's accuracy superiority (p_Holm \u2264 1.44\u00d710\u207b\u2074, Cohen's d_z \u2265 7.55). Finally, Green AI ablations show that FP16 automatic mixed precision (AMP) cuts MediumCNN VRAM by 39.3% and training NVML energy by 35.4% (p = 0.0040) with +0.08 pp accuracy, while RTX 4050 GPU inference delivers 5.66\u00d7\u201341.58\u00d7 speedups and 2.46\u00d7\u201316.60\u00d7 lower CodeCarbon energy than i7-13650HX CPU execution.",
        size=8.5,
        bold=True,
    )

    p_kw = doc.add_paragraph()
    p_kw.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    p_kw.paragraph_format.space_after = Pt(5)
    add_run_styled(p_kw, "Index Terms\u2014", size=8.5, bold=True, italic=True)
    add_run_styled(
        p_kw,
        "Algorithm analysis, computational complexity, Green AI, deep learning, energy efficiency, CIFAR-10, memory footprint, performance-cost trade-off.",
        size=8.5,
        bold=True,
    )

    # Section I: Introduction
    add_ieee_section(doc, "I", "Introduction")
    add_body_para(
        doc,
        'Modern artificial intelligence research has achieved remarkable advances in visual recognition, natural language understanding, and sequential decision-making primarily by scaling model depth, parameter counts, and training corpus sizes. As highlighted by Strubell et al. [1] and Schwartz et al. [2], this "Red AI" paradigm treats predictive accuracy as the sole figure of merit, obscuring the financial, hardware-accessibility, and environmental costs of model development. In response, the "Green AI" agenda advocates reporting computational work, runtime, memory footprint, and energy consumption alongside accuracy so that algorithmic trade-offs are transparent and reproducible [2], [3].',
        indent=False,
    )
    add_body_para(
        doc,
        "In classical algorithm analysis, asymptotic Big-O bounds characterize how execution time and memory grow with input size n. For neural networks, however, translating theoretical complexity into real-world hardware cost is non-trivial. Two architectures with similar parameter counts or floating-point operation (FLOP) counts can exhibit markedly different wall-clock latency, peak video RAM (VRAM), power draw, and net electrical energy E(n) = P_avg \u00b7 T(n) depending on arithmetic intensity, spatial weight reuse, kernel launch frequency, memory bandwidth saturation, and training-versus-inference execution asymmetry [4], [5]. Moreover, relying solely on single runs, uncalibrated CPU Thermal Design Power (TDP) estimates, or coarse start/end power snapshots obscures variance and hardware dynamics [4], [6]."
    )
    add_body_para(
        doc,
        "To bridge classical complexity theory and hardware-level empirical profiling, this paper conducts a controlled, multi-dimensional complexity study within a single task domain\u2014image classification on CIFAR-10 [7]\u2014comparing four architectures spanning distinct inductive biases and capacities: a dense Multi-Layer Perceptron (MLP), a lightweight two-block convolutional network (SmallCNN), a three-block VGG-style network (MediumCNN), and a four-stage residual network (DeepCNN/ResNetCIFAR) [8]. Rather than comparing heterogeneous problem domains, all four models share identical data splits, preprocessing, optimizer configuration, hardware, and instrumentation. Our main contributions are:"
    )
    add_bullet_para(doc, "1) Multi-Dimensional Experimental Protocol:", "We execute 100 deterministic runs (4 architectures \u00d7 5 stratified subset sizes n \u2208 [5k, 50k] \u00d7 5 random seeds), reporting sample mean \u00b1 std across predictive metrics (Accuracy, Macro Precision/Recall/F1, ROC-AUC) and computational dimensions (Time, RAM, VRAM, Energy, CO2e).")
    add_bullet_para(doc, "2) Isolated Training vs. Inference Telemetry:", "Using a custom PhaseProfiler, we isolate training (10 epochs) and 10\u00d7 repeated test inference (100,000 forward samples), combining 30 ms NVML power integration, PyTorch CUDA memory allocators, psutil host RAM polling, and CodeCarbon process accounting.")
    add_bullet_para(doc, "3) Theory-to-Measurement Reconciliation:", "We verify formal O(E \u00b7 n \u00b7 C_model) time/energy scaling (\u03b1 \u2208 [0.885, 1.151]), n-invariant batch VRAM scaling, E_NVML \u2248 P_avg \u00b7 T physical consistency (R\u00b2 = 0.99999), and two structural inversions showing why FLOPs and arithmetic intensity\u2014not parameter count\u2014govern GPU energy.")
    add_bullet_para(doc, "4) Pareto Efficiency, Statistical Rigor & Green AI Ablations:", "We quantify accuracy-per-Joule, images-per-Joule, and Pareto frontiers validated with paired 5-seed Holm\u2013Bonferroni t-tests and Cohen's d_z, and measure real energy/VRAM savings via FP16 mixed-precision (AMP) and CPU-vs-GPU inference ablations.")

    # Section II: Related Work
    add_ieee_section(doc, "II", "Related Work")
    add_body_para(
        doc,
        "Research on sustainable and resource-aware artificial intelligence sits at the intersection of carbon accounting frameworks, hardware-aware architectural complexity analysis, and empirical energy benchmarking across application domains. We synthesize prior work across three thematic axes and articulate the specific experimental gap addressed by our controlled study.",
        indent=False,
    )
    add_ieee_subsection(doc, "A", "Green AI and Energy/Carbon Measurement Frameworks")
    add_body_para(
        doc,
        "The environmental cost of modern deep learning gained prominence when Strubell et al. [1] quantified the electricity consumption, financial expense, and CO2-equivalent (CO2e) emissions of large-scale NLP pipelines, demonstrating that exhaustive neural architecture search and hyperparameter tuning impose severe carbon and accessibility barriers. Schwartz et al. [2] formalized this concern by contrasting accuracy-maximizing Red AI with efficiency-aware Green AI, advocating that computational budget\u2014measured in FLOPs, runtime, and energy\u2014be reported alongside predictive accuracy."
    )
    add_body_para(
        doc,
        "To operationalize such reporting, Lacoste et al. [9] introduced an emissions model linking hardware power draw, training duration, and regional grid carbon intensity. Henderson et al. [3] surveyed NeurIPS publications to expose widespread underreporting of environmental cost and released experiment-impact-tracker to automate real-time CPU, GPU, and memory telemetry. Anthony et al. [10] extended runtime tracking with Carbontracker to predict full-run emissions from early epochs. At datacenter scale, Patterson et al. [11] showed that architectural choices, specialized accelerators, and low-carbon regional grids can jointly vary training CO2e emissions by 100\u00d7\u20131,000\u00d7. In Python, CodeCarbon [12] has emerged as a widely adopted open-source tracker combining hardware telemetry and TDP models with regional grid emission factors."
    )
    add_body_para(
        doc,
        "Building on CodeCarbon v2.4.1 and FVCore structural descriptors, Iyer et al. [5] proposed a Green AI recommendation framework profiling 276 compression experiments (L1 unstructured pruning and INT4/INT8 post-training quantization) across seven CNNs and two Transformers. Regression models predicted memory and latency reductions with R\u00b2 > 0.95, whereas energy and CO2 predictions achieved lower accuracy (R\u00b2 = 0.71 and 0.73) due to noise in CodeCarbon's CPU TDP estimation. Crucially, compression increased runtime resident memory in six of nine architectures (by up to 152%\u2013190% in VGG11/VGG16) and unconstrained single-objective energy minimization selected aggressive pruning (r = 0.75) on VGG11 despite a 97.3% fidelity collapse. However, Iyer et al. [5] restricted profiling to CPU-only inference, leaving GPU VRAM dynamics, continuous GPU power integration, and multi-seed training scaling unexplored."
    )

    add_ieee_subsection(doc, "B", "Hardware-Aware and CPU/GPU Complexity Studies")
    add_body_para(
        doc,
        "Hardware architecture fundamentally governs how algorithmic operations translate into wall-clock latency and energy. Zhang and Li [13] reviewed embedded AI deployment across FPGAs, ASICs, and embedded GPUs alongside lightweight networks (MobileNet, SqueezeNet, ShuffleNet), quantization, pruning, and binarization. Their synthesis underscores that lower instantaneous power draw does not guarantee lower total energy if latency expands proportionally\u2014for example, spiking neural networks saved 42% power over CNNs on GTSRB while failing to reduce net energy due to prolonged inference latency."
    )
    add_body_para(
        doc,
        "Saray \u00c7etinkaya and Sertba\u015f [4] benchmarked CNN (MNIST), LSTM (time series), and RNN (IMDB) workloads across an Intel Xeon CPU, an NVIDIA Tesla T4, and a Tesla V100-SXM2 using nvidia-smi. A CNN requiring 1,928 s on CPU completed in 178 s on the T4 (10.8\u00d7 speedup), even though the GPU exhibited a larger dynamic power delta (+23 W vs. +5 W), illustrating why total energy depends on the power\u2013time product and motivating the Energy-Delay Product (EDP). Nevertheless, that study relied on single runs, start/end power snapshots rather than continuous numerical integration, and different datasets per model family. From a foundational systems perspective, Penev et al. [14] evaluated Particle Swarm Optimization, Differential Evolution, and Free Search using a wall-socket power meter; because active full-load system power remained nearly invariant (~185 W vs. 166 W standby), energy scaled almost linearly with execution time (1.58\u201319.63 Wh vs. 31.35\u201351.93 Wh)."
    )

    add_ieee_subsection(doc, "C", "Algorithmic and Inference Energy Efficiency Across Domains")
    add_body_para(
        doc,
        "Empirical energy studies confirm that asymptotic complexity or parameter count alone rarely predicts actual energy usage. Akp\u0131nar et al. [6] compared MergeSort vs. three-way QuickSort (10^4\u20135\u00d710^5 elements) and classical O(n\u00b3) vs. hybrid Strassen matrix multiplication in pure Python using CodeCarbon and Turkey's grid factor (0.469 kgCO2e/kWh); structured inputs altered sorting energy by 14.0%\u201375.9% and hybrid Strassen cut 512\u00d7512 energy by 47.4% (245 J vs. 466 J), while CodeCarbon's CPU-load fallback defaulted to 80 W on unsupported CPUs. In clinical laboratory inference, Yu et al. [15] measured Intel RAPL counters across 100 repeats of nine classifiers on tabular datasets, finding that XGBoost achieved both lowest latency (0.39\u20130.47 ms) and lowest CPU package power (9.42\u20139.98 W) while outperforming pruned/quantized neural networks. In Turkish NLP, Ko\u00e7 and \u00c7etinta\u015f [16] fine-tuned BERTurk, DistilBERTurk, and ConvBERTurk on 65,000 Humir-Sentiment reviews on Apple M2; doubling batch size from 16 to 32 shortened training time and reduced CO2 while increasing peak RAM (ConvBERTurk: 1,836 MB to 2,737 MB), and DistilBERTurk roughly halved energy (0.046\u20130.050 kWh) relative to ConvBERTurk (0.104\u20130.109 kWh)."
    )

    add_ieee_subsection(doc, "D", "Research Gap Addressed by This Study")
    add_body_para(
        doc,
        "Synthesizing these seven contemporary studies alongside foundational Green AI literature exposes four clear methodological gaps: (1) Proxy vs. Direct GPU Energy Telemetry: prior studies rely on CPU TDP proxies [5], [6], constant-wattage assumptions [16], or coarse start/end nvidia-smi readings [4], whereas we combine 30 ms NVML power trace integration (E_NVML = \u222b P(t) dt) with CodeCarbon accounting and P_avg \u00b7 T validation; (2) Controlled Dataset-Size Scaling: we provide a unified 5-seed scaling study across n \u2208 {5k, 10k, 20k, 35k, 50k} on CIFAR-10 [7]; (3) Training-vs-Inference Separation: we quantify per-model training-vs-inference time, VRAM, and energy asymmetry on identical hardware; and (4) Parameters vs. FLOPs Divergence: benchmarking an MLP, two plain CNNs, and a residual network [8] isolates how arithmetic intensity, spatial weight reuse, and GPU utilization govern time\u2013space\u2013energy\u2013accuracy trade-offs."
    )

    # Section III: Theoretical Background and Complexity Analysis
    add_ieee_section(doc, "III", "Theoretical Background and Complexity Analysis")
    add_body_para(
        doc,
        "To establish falsifiable expectations prior to empirical benchmarking, we formalize the asymptotic time complexity, analytical operation counts (MACs and FLOPs), parameter and activation memory space complexity, and the physical energy model connecting algorithmic structure to GPU execution.",
        indent=False,
    )
    add_ieee_subsection(doc, "A", "Benchmark Architectures and Layer Dimensions")
    add_body_para(
        doc,
        "All four models operate on normalized CIFAR-10 [7] RGB tensors of shape (B, 3, 32, 32) and output logits over C = 10 classes, where B denotes the mini-batch size:"
    )
    add_bullet_para(doc, "MLP:", "Flattens the 3\u00d732\u00d732 = 3,072 input and applies three dense stages: Linear(3072\u2192512) \u2192 BN1d \u2192 ReLU \u2192 Dropout(0.2) \u2192 Linear(512\u2192256) \u2192 BN1d \u2192 ReLU \u2192 Dropout(0.2) \u2192 Linear(256\u219210).")
    add_bullet_para(doc, "SmallCNN:", "Two convolutional blocks, each with bias-free 3\u00d73 Conv2d (padding=1, stride=1), BN2d, ReLU, and 2\u00d72 MaxPool2d (stride=2), mapping channels 3\u219232 (32\u00d732\u219216\u00d716) and 32\u219264 (16\u00d716\u21928\u00d78), followed by AdaptiveAvgPool2d(1) and Linear(64\u219210).")
    add_bullet_para(doc, "MediumCNN:", "A VGG-style three-block network stacking two bias-free 3\u00d73 Conv2d+BN2d+ReLU layers per block before 2\u00d72 MaxPool2d, progressing 3\u219264 (32\u00d732\u219216\u00d716), 64\u2192128 (16\u00d716\u21928\u00d78), and 128\u2192256 (8\u00d78\u21924\u00d74), followed by AdaptiveAvgPool2d(1) and Linear(256\u219210).")
    add_bullet_para(doc, "DeepCNN (ResNetCIFAR):", "Following residual learning principles [8], uses a 3\u00d73 stem (3\u219232, BN2d+ReLU) at 32\u00d732, four residual stages with widths [32, 64, 128, 256] and two 2-layer 3\u00d73 BasicBlocks per stage (strides [1, 2, 2, 2], with 1\u00d71 projection shortcuts on downsampling stages 2\u20134), ending with AdaptiveAvgPool2d(1) and Linear(256\u219210).")

    add_ieee_subsection(doc, "B", "Asymptotic Time Complexity and Analytical MACs/FLOPs")
    add_body_para(
        doc,
        "Let C_model denote the forward-pass compute cost (in MACs or FLOPs) per sample. A dense Linear layer mapping d_in to d_out requires:"
    )
    add_equation(doc, "MAC_lin = d_in \u00b7 d_out,    O(d_in \u00b7 d_out)", 1)
    add_body_para(
        doc,
        "corresponding to 2 d_in d_out FLOPs (plus d_out FLOPs for bias). A 2D convolutional layer with K\u00d7K kernel mapping C_in to C_out channels over output size H_out \u00d7 W_out performs:",
        indent=False,
    )
    add_equation(doc, "MAC_conv = H_out \u00b7 W_out \u00b7 C_in \u00b7 C_out \u00b7 K\u00b2", 2, font_size=8.5)
    add_body_para(
        doc,
        "which belongs to O(H_out W_out C_in C_out K\u00b2), with FLOP_conv = 2 MAC_conv when bias is omitted prior to Batch Normalization (as in all our CNNs). Batch Normalization adds 2 MAC-equivalents (4 FLOPs) per element. Backpropagation requires ~2\u00d7 forward MACs (activation gradients plus weight gradients), yielding ~3 C_model per training sample. Over E epochs on subset size n with mini-batch size B:",
        indent=False,
    )
    add_equation(doc, "T_train(n, E) = \u0398(E \u00b7 n \u00b7 C_model)", 3)
    add_body_para(
        doc,
        "whereas a single forward pass over N_test images incurs O(N_test \u00b7 C_model) independent of training subset size n, with 3\u00d7 lower per-sample arithmetic cost and no optimizer update overhead.",
        indent=False,
    )

    # Wide Table I in 1-column continuous section for crisp non-truncated readability
    add_continuous_section(doc, cols=1)
    add_ieee_table(
        doc,
        "TABLE I. ANALYTICAL PARAMETER COUNT, MODEL FOOTPRINT, OPERATION COMPLEXITY (PER 3\u00d732\u00d732 SAMPLE), ARITHMETIC INTENSITY PROXY, AND ACTIVATION MEMORY",
        [
            "Model",
            "Params (P)",
            "Size (MiB)",
            "Conv+Lin MACs",
            "Total MACs",
            "Total FLOPs",
            "FLOPs/Param",
            "Act. Elems (A_tot)",
            "Act. (B=128, MiB)",
        ],
        [
            ["MLP", "1,708,810", "6.5245", "1,706,496", "1,708,032", "3,416,842", "2.00", "778", "0.38"],
            ["SmallCNN", "20,138", "0.0776", "5,603,968", "5,702,272", "11,404,554", "566.32", "61,514", "30.04"],
            ["MediumCNN", "1,148,874", "4.3895", "152,766,976", "153,225,728", "306,451,466", "266.74", "258,314", "126.13"],
            ["DeepCNN (ResNetCIFAR)", "2,797,610", "10.6905", "139,299,328", "139,913,728", "279,827,466", "100.02", "307,466", "150.13"],
        ],
        [1.25, 0.70, 0.65, 0.85, 0.80, 0.80, 0.78, 0.75, 0.67],
        font_size=7.5,
    )
    add_continuous_section(doc, cols=2)

    add_body_para(
        doc,
        "Table I exposes two striking structural inversions: (1) MLP vs. SmallCNN: MLP stores 84.9\u00d7 more parameters (1.71M vs. 20.1k), yet each dense weight is used once per image (FLOPs/P = 2.00), whereas SmallCNN reuses 3\u00d73 kernels spatially to reach 566.32 FLOPs/P and 3.34\u00d7 higher total FLOPs (11.40M vs. 3.42M). (2) MediumCNN vs. DeepCNN: DeepCNN has 2.43\u00d7 more parameters (2.80M vs. 1.15M), yet MediumCNN performs 9.5% more FLOPs (306.45M vs. 279.83M) because MediumCNN widens channels to 64 at full 32\u00d732 resolution and 128 at 16\u00d716, whereas DeepCNN retains 32 channels in Stage 1.",
        indent=False,
    )

    add_ieee_subsection(doc, "C", "Space Complexity and Theoretical Energy Model")
    add_body_para(
        doc,
        "Memory consumption on GPU and host RAM decomposes into static model state and batch-proportional activation tensors:"
    )
    add_equation(doc, "S_infer(B)=O(P+B\u00b7A_peak), S_train(B)=O(4P+B\u00b7A_tot)", 4, font_size=7.6)
    add_body_para(
        doc,
        "Under FP32 with AdamW, training retains weights (P), gradients (P), and first/second moment buffers (2P) plus cumulative intermediate activations B \u00b7 A_tot. Consequently, DeepCNN requires 150.13 MiB in FP32 batch activations (+19.0% over MediumCNN's 126.13 MiB), while training VRAM remains invariant with dataset size n. Electrical energy over interval [0, T(n)] and carbon emissions follow [4], [9], [12], [14], [16]:",
        indent=False,
    )
    add_equation(doc, "E(n) = \u222b[0, T(n)] P_gpu(t) dt = P_avg \u00b7 T(n)", 5)
    add_equation(doc, "C_CO2e(n) = (E(n) / 3.6\u00d710\u2076) \u00b7 I_grid", 6)
    add_body_para(
        doc,
        "Combining Eqs. (3) and (5) explains why empirical energy diverges from parameter counts: (i) under the roofline model, MLP's 2.00 FLOPs/P saturates GDDR6 memory bandwidth rather than CUDA cores, lowering P_dyn(t), whereas MediumCNN's 266.74 FLOPs/P drives compute-bound wattage; (ii) at small n, host dispatch and kernel-launch overheads inflate idle power integration; and (iii) DeepCNN invokes 20 sequential convolutional layers plus residual additions vs. 6 in MediumCNN, creating extra dispatch latency during backpropagation.",
        indent=False,
    )

    # Section IV: Methodology and Experimental Setup
    add_ieee_section(doc, "IV", "Methodology and Experimental Setup")
    add_ieee_subsection(doc, "A", "Dataset and Stratified Scaling Protocol")
    add_body_para(
        doc,
        "We benchmark on CIFAR-10 [7] (60,000 32\u00d732 RGB images across 10 balanced classes: 50,000 train, 10,000 test), normalized channel-wise with \u03bc = (0.4914, 0.4822, 0.4465) and \u03c3 = (0.2470, 0.2435, 0.2616) without stochastic augmentation so every model receives bit-identical inputs. Using StratifiedShuffleSplit, we generated 25 nested class-balanced training subsets across n \u2208 {5,000, 10,000, 20,000, 35,000, 50,000} and seeds s \u2208 {42, 123, 456, 789, 2026} (saved to splits.json) and pre-materialized normalized TensorDataset objects in host memory to eliminate PIL/disk-I/O jitter."
    )

    add_ieee_subsection(doc, "B", "Hardware, Software, and Training Protocol")
    cpu = env["cpu"]
    gpu = env["gpu"]["devices"][0]
    libs = env["libraries"]
    add_body_para(
        doc,
        f"All 100 runs executed sequentially on a dedicated workstation: {cpu['name']} ({cpu['physical_cores']} cores / {cpu['logical_cores']} threads, {cpu['max_freq_mhz']:.0f} MHz), {env['ram']['total_gb']:.2f} GiB ({env['ram']['total_mb']:.2f} MB) RAM, and {gpu['name']} ({gpu['total_vram_mb']:.1f} MB / {gpu['total_vram_gb']:.1f} GB GDDR6 VRAM, Compute Capability {gpu['compute_capability']}, {gpu['multi_processor_count']} SMs, {gpu['power_limit_w']:.1f} W power limit, Driver {env['gpu']['nvidia_driver_version']}). Software environment: {env['os']['platform']}, Python {env['python']['version']}, PyTorch {libs['torch']} (CUDA {env['gpu']['torch_cuda_version']}, cuDNN {env['gpu']['cudnn_version']}), torchvision {libs['torchvision']}, scikit-learn {libs['scikit-learn']}, CodeCarbon {libs['codecarbon']}, psutil {libs['psutil']}, and nvidia-ml-py {libs['nvidia-ml-py']}. Every run used AdamW (lr = 1e-3), CosineAnnealingLR (T_max = 10), CrossEntropyLoss, B = 128, E = 10 epochs, strict deterministic seeding (cudnn.deterministic=True, benchmark=False), and untimed CUDA context warmup."
    )

    add_ieee_subsection(doc, "C", "Isolated Training and Inference Profiling (PhaseProfiler)")
    add_body_para(
        doc,
        "A custom PhaseProfiler context manager profiled training and inference separately: (1) Wall-clock time via time.perf_counter() bracketed by torch.cuda.synchronize(); (2) Host process RSS RAM via psutil sampled every 30 ms alongside PyTorch torch.cuda.max_memory_allocated() / reserved() and NVML VRAM; (3) Continuous NVML GPU power P(t) and utilization polling at 30 ms intervals integrated via the trapezoidal rule E_NVML = \u222b P(t) dt and checked against P_avg \u00b7 T; and (4) CodeCarbon v3.3.3 OfflineEmissionsTracker (country_iso_code='TUR', tracking_mode='process') estimating CPU+GPU+RAM energy and CO2e. Between phases, optimizer/scheduler buffers were freed (gc.collect(), torch.cuda.empty_cache()) and an untimed eval warmup ran. Because one 10,000-image GPU pass finishes in <1.1 s, inference was profiled over 10\u00d7 repeated passes (100,000 samples) and normalized to 1\u00d7 pass (10k images) and per-sample latency/energy. All 20 (model, n) groups report sample mean \u00b1 std (ddof=1) across 5 seeds."
    )

    add_ieee_subsection(doc, "D", "Statistical Significance and Green AI Ablation Protocols")
    add_body_para(
        doc,
        "Every (m, n) configuration is reported as sample mean \u00b1 std (ddof=1) across 5 seeds, alongside linear (y = an + b) and log\u2013log power-law (y = cn^\u03b1) scaling regressions. To test statistical significance across the 6 architecture pairs at n = 50,000 (N = 5 paired seeds), we compute two-sided paired Student's t-tests, 95% t-confidence intervals, Holm\u2013Bonferroni adjustments (p_Holm), paired Cohen's d_z = d_bar / s_d, and exact two-sided Wilcoxon signed-rank tests (noting that N = 5 imposes a theoretical lower bound of p_Wilc = 2 \u00d7 0.5\u2075 = 0.0625 even when all five seeds agree directionally)."
    )
    add_body_para(
        doc,
        "We also executed two controlled Green AI ablation suites across all five seeds while keeping baseline FP32 logs untouched: (i) FP16 Mixed Precision (AMP) on MediumCNN and DeepCNN at n = 50,000 (10 CUDA runs) using torch.amp.autocast(device_type='cuda', dtype=torch.float16) with GradScaler('cuda') during training and autocast during 10\u00d7 inference; and (ii) CPU vs. GPU Inference on the Intel Core i7-13650HX CPU (device='cpu', B = 128, 10,000 test images across all 4 models \u00d7 5 seeds = 20 runs; 5\u00d7 repeats for MLP/SmallCNN, 1\u00d7 for MediumCNN/DeepCNN) profiled via CodeCarbon for system energy and CO2e."
    )
    # Section V: Experimental Results and Discussion
    add_ieee_section(doc, "V", "Experimental Results and Discussion")
    add_ieee_subsection(doc, "A", "Full-Dataset Benchmark Results (n = 50,000)")
    add_body_para(
        doc,
        f"Table II summarizes all four architectures at n = 50,000 across five seeds (0 missing runs; accuracy std \u2264 0.36 pp). MLP ({fmt_ms(mlp50, 'test_accuracy_pct')}%) and SmallCNN ({fmt_ms(s50, 'test_accuracy_pct')}%) plateau near 58% accuracy, confirming that flattened pixel representations and shallow 2-block receptive fields limit spatial abstraction. Deeper multi-block representations lift accuracy by nearly 30 pp: MediumCNN achieves the highest accuracy ({fmt_ms(m50, 'test_accuracy_pct')}%, Macro F1 {fmt_ms(m50, 'test_macro_f1_pct')}%, ROC-AUC {fmt_ms(m50, 'test_macro_roc_auc', 4)}), outperforming DeepCNN ({fmt_ms(d50, 'test_accuracy_pct')}%, ROC-AUC {fmt_ms(d50, 'test_macro_roc_auc', 4)}) by +2.32 pp under the 10-epoch unaugmented schedule where DeepCNN's 2.80M parameters mildly overfit (train loss 0.0079 vs. test loss 0.5832)."
    )

    # Wide Table II
    add_continuous_section(doc, cols=1)
    t2_rows = []
    for mdl in ["MLP", "SmallCNN", "MediumCNN", "DeepCNN"]:
        d = summary[(mdl, 50000)]
        t2_rows.append([
            mdl,
            fmt_ms(d, "test_accuracy_pct", 2),
            fmt_ms(d, "test_macro_f1_pct", 2),
            fmt_ms(d, "test_macro_roc_auc", 4),
            fmt_ms(d, "train_wall_time_s", 2),
            fmt_ms(d, "infer_wall_time_s", 3),
            fmt_ms(d, "train_peak_vram_allocated_mb", 1),
            fmt_ms(d, "train_peak_ram_mb", 1),
            fmt_ms(d, "train_energy_nvml_j", 1),
            fmt_ms(d, "infer_energy_nvml_j", 2),
            fmt_ms(d, "train_codecarbon_co2_g", 4),
        ])
    add_ieee_table(
        doc,
        "TABLE II. FULL EXPERIMENTAL PERFORMANCE, RESOURCE, AND ENERGY SUMMARY AT n = 50,000 (MEAN \u00b1 STD ACROSS 5 SEEDS)",
        [
            "Model", "Acc (%)", "Macro F1 (%)", "ROC-AUC", "Train T (s)",
            "Infer 10k (s)", "VRAM (MB)", "RAM (MB)", "Train E_NVML (J)",
            "Infer E_NVML (J)", "Train CO2 (g)"
        ],
        t2_rows,
        [0.62, 0.61, 0.63, 0.65, 0.72, 0.60, 0.52, 0.66, 0.77, 0.65, 0.82],
        font_size=6.7,
    )
    add_ieee_figure(
        doc,
        FIGURES_DIR / "fig1_scaling_curves.png",
        "Fig. 1. Dataset-size scaling across n \u2208 [5,000, 50,000] (mean \u00b1 1 std over 5 seeds): (a) training wall-clock time, (b) peak GPU VRAM allocated and host RAM, (c) NVML GPU and CodeCarbon system training energy, and (d) test accuracy and Macro F1-Score.",
        5.90,
    )
    add_continuous_section(doc, cols=2)

    add_ieee_subsection(doc, "B", "Dataset Size Scaling Curves (n = 5k to 50k)")
    add_body_para(
        doc,
        "Tables III and IV and Fig. 1 detail dataset-size scaling across all 20 experimental conditions. Confirming Eq. (3), training wall-clock time scales linearly with n (\u03b1 \u2208 [0.885, 1.148], Pearson r \u2208 [0.9311, 0.9953]), and NVML GPU energy exhibits near-unit power-law exponents (\u03b1 = 1.088 for MLP, 1.151 for SmallCNN, 1.021 for MediumCNN, 0.939 for DeepCNN; CodeCarbon linear R\u00b2 up to 0.9974 on MediumCNN). Confirming Eq. (4), peak allocated VRAM depends strictly on architecture and batch size B = 128, remaining invariant across n = 5k\u219250k (50.7, 94.4, 312.4, and 350.2\u2013350.6 MB). Conversely, test accuracy exhibits diminishing power-law returns (\u03b1 \u2208 [0.100, 0.145], power-law R\u00b2 \u2208 [0.9656, 0.9942]): expanding MediumCNN from n = 35k to 50k adds 1,953.3 J for only +1.75 pp accuracy."
    )

    # Narrow Table III (Scaling summary) & Table IV (Scaling fits) cleanly in 1-col side-by-side or stacked in 1-col
    add_continuous_section(doc, cols=1)
    t3_rows = []
    for mdl in ["MLP", "SmallCNN", "MediumCNN", "DeepCNN"]:
        for n in [5000, 10000, 20000, 35000, 50000]:
            d = summary[(mdl, n)]
            t3_rows.append([
                mdl,
                f"{n:,}",
                fmt_ms(d, "test_accuracy_pct", 2),
                fmt_ms(d, "train_wall_time_s", 2),
                fmt_ms(d, "train_peak_vram_allocated_mb", 1),
                fmt_ms(d, "train_energy_nvml_j", 1),
                fmt_ms(d, "train_codecarbon_energy_j", 1),
            ])
    add_ieee_table(
        doc,
        "TABLE III. DATASET SIZE SCALING ACROSS ALL FOUR ARCHITECTURES (MEAN \u00b1 STD ACROSS 5 SEEDS)",
        ["Model", "n", "Acc (%)", "Train T (s)", "VRAM (MB)", "Train E_NVML (J)", "Train E_CC (J)"],
        t3_rows,
        [1.00, 0.70, 1.05, 1.05, 0.95, 1.25, 1.25],
        font_size=6.8,
    )

    keep_metrics = {"Train Time (s)", "Train NVML Energy (J)", "Train CodeCarbon Energy (J)", "Test Accuracy (%)"}
    short_lbl = {
        "Train Time (s)": "Train Time (s)",
        "Train NVML Energy (J)": "NVML Energy (J)",
        "Train CodeCarbon Energy (J)": "CC Energy (J)",
        "Test Accuracy (%)": "Test Acc (%)",
    }
    t4_rows = []
    for row in scaling_fits:
        if row["metric_label"] in keep_metrics:
            r2_lin = f"{float(row['linear_r2']):.4f}" if row["linear_r2"] else "---"
            r2_pow = f"{float(row['power_r2_linear']):.4f}" if row["power_r2_linear"] else "---"
            pr = f"{float(row['pearson_r']):.4f}" if row["pearson_r"] else "---"
            t4_rows.append([
                row["model"],
                short_lbl[row["metric_label"]],
                f"{float(row['linear_slope']):.3e}",
                r2_lin,
                f"{float(row['power_exponent_alpha']):.3f}",
                r2_pow,
                pr,
            ])
    add_ieee_table(
        doc,
        "TABLE IV. EMPIRICAL LINEAR (y = an + b) AND POWER-LAW (y = cn\u1d45) SCALING FITS VS. DATASET SIZE n (25 RUNS/MODEL)",
        ["Model", "Metric", "Slope a", "Lin R\u00b2", "Exponent \u03b1", "Pow R\u00b2", "Pearson r"],
        t4_rows,
        [0.95, 1.35, 0.95, 0.95, 0.95, 0.95, 1.15],
        font_size=6.8,
    )
    add_continuous_section(doc, cols=2)

    add_ieee_subsection(doc, "C", "Training vs. Inference Cost Asymmetry")
    add_body_para(
        doc,
        f"Fig. 2 contrasts 10-epoch training (n = 50,000) against a single normalized 10,000-image inference pass. Training requires 94.3\u00d7 (MLP), 116.8\u00d7 (SmallCNN), 128.2\u00d7 (MediumCNN), and 212.2\u00d7 (DeepCNN) longer wall-clock time, and 126.7\u00d7, 206.6\u00d7, 157.5\u00d7, and 230.4\u00d7 higher NVML GPU energy, exceeding the 50\u00d7 sample-exposure ratio by 2.5\u00d7\u20134.6\u00d7 due to the 3\u00d7 forward/backward cost, optimizer steps, and higher active GPU wattage ({m50['train_mean_power_w_mean']:.2f} W train vs. {m50['infer_mean_power_w_mean']:.2f} W infer on MediumCNN). Inference peak VRAM drops from {m50['train_peak_vram_allocated_mb_mean']:.1f} MB to {m50['infer_peak_vram_allocated_mb_mean']:.1f} MB on MediumCNN and from {d50['train_peak_vram_allocated_mb_mean']:.1f} MB to {d50['infer_peak_vram_allocated_mb_mean']:.1f} MB on DeepCNN, directly confirming Eq. (4)."
    )

    add_continuous_section(doc, cols=1)
    add_ieee_figure(
        doc,
        FIGURES_DIR / "fig2_train_vs_infer_breakdown.png",
        "Fig. 2. Training (10 epochs at n = 50,000) versus normalized 1\u00d7 inference (10,000 test images) breakdown across all four models (mean \u00b1 1 std): (a) wall-clock time, (b) peak GPU VRAM allocated, and (c) NVML GPU energy.",
        6.35,
    )
    add_continuous_section(doc, cols=2)

    add_ieee_subsection(doc, "D", "Theoretical Complexity vs. Empirical Measurements")
    add_body_para(
        doc,
        "Cross-model regression at n = 50,000 confirms that analytical total FLOPs strongly predicts training NVML energy (R\u00b2 = 0.9458, r = 0.9725), inference NVML energy (R\u00b2 = 0.9948, r = 0.9974, Spearman \u03c1 = 1.0000), inference latency (R\u00b2 = 0.9725), and peak VRAM (R\u00b2 = 0.9623), whereas parameter count correlates weakly (R\u00b2 = 0.3525 for train energy, 0.1946 for infer energy, 0.2875 for VRAM). Both theoretical inversions from Section III are empirically confirmed: (1) SmallCNN has 84.9\u00d7 fewer parameters than MLP yet consumes 3.50\u00d7 higher training energy (1,099.1 J vs. 314.2 J) and nearly 3\u00d7 higher average wattage (45.87 W at 50.2% GPU utilization vs. 15.57 W at 34.5% utilization) because spatial kernel reuse (566.32 vs. 2.00 FLOPs/P) shifts execution from GDDR6 bandwidth-bound to compute-bound; (2) DeepCNN has 8.7% fewer FLOPs than MediumCNN (279.83M vs. 306.45M), which translates accurately during forward inference (0.831 s / 38.28 J vs. 1.078 s / 45.29 J), yet during training DeepCNN incurs 27.6% longer runtime (176.34 s vs. 138.20 s) and 23.6% higher energy (8,818.4 J vs. 7,131.1 J) due to 20 sequential conv layers, residual additions, and 19.0% larger backward activation buffers."
    )

    add_ieee_subsection(doc, "E", "Performance\u2013Computational Cost Trade-Off Analysis")
    add_body_para(
        doc,
        "Table V and Fig. 3 quantify multi-objective trade-offs at n = 50,000. MLP achieves the highest energy efficiency (0.1913 Acc%/J, 685.9 F1%/Wh, 4,165.5 infer images/J at 0.248 mJ/sample) when ~58% accuracy suffices. SmallCNN occupies only 0.0776 MiB (20,138 parameters) with the lowest single-sample latency (0.0205 ms/sample), serving ultra-compact flash-constrained edge devices. For high-accuracy vision, MediumCNN (87.24%, 7,131.1 J, 312.4 MB VRAM) strictly Pareto-dominates DeepCNN (84.92%, 8,818.4 J, 350.5 MB VRAM) in training energy (\u221219.1%), training time (\u221221.6%), VRAM (\u221210.9%), parameter footprint (\u221258.9%), and accuracy (+2.32 pp), confirming that excessive residual depth under constrained 10-epoch budgets adds energy and memory overhead without accuracy gains."
    )

    add_continuous_section(doc, cols=1)
    t5_rows = []
    for mdl in ["MLP", "SmallCNN", "MediumCNN", "DeepCNN"]:
        d = summary[(mdl, 50000)]
        t5_rows.append([
            mdl,
            f"{int(round(d['parameters_mean'])):,}",
            f"{d['flops_m_mean']:.2f}",
            fmt_ms(d, "test_accuracy_pct", 2),
            fmt_ms(d, "train_energy_nvml_j", 1),
            fmt_ms(d, "acc_pct_per_train_j", 4),
            fmt_ms(d, "f1_pct_per_train_wh", 1),
            fmt_ms(d, "train_samples_per_j", 1),
            fmt_ms(d, "infer_samples_per_j", 1),
        ])
    add_ieee_table(
        doc,
        "TABLE V. COMPUTATIONAL COST, ENERGY, AND ACCURACY-PER-JOULE EFFICIENCY TRADE-OFF AT n = 50,000 (MEAN \u00b1 STD)",
        ["Model", "Params", "FLOPs (M)", "Acc (%)", "Train E (J)", "Acc%/J", "F1%/Wh", "Train Img/J", "Infer Img/J"],
        t5_rows,
        [0.80, 0.72, 0.65, 0.85, 0.90, 0.85, 0.82, 0.83, 0.83],
        font_size=7.0,
    )
    add_ieee_figure(
        doc,
        FIGURES_DIR / "fig3_tradeoff_pareto.png",
        "Fig. 3. Multi-dimensional performance\u2013cost trade-offs at n = 50,000 (mean \u00b1 1 std): (a) test accuracy vs. training NVML energy (bubble area proportional to parameter count) showing the Pareto frontier, (b) test accuracy vs. single-sample inference latency, and (c) training NVML energy vs. forward FLOPs per sample.",
        6.35,
    )
    add_continuous_section(doc, cols=2)

    add_ieee_subsection(doc, "F", "NVML Power Traces, P_avg\u00b7T Validation, and CodeCarbon")
    add_body_para(
        doc,
        "Fig. 4(a)\u2013(b) reveals distinct hardware power profiles at n = 50,000: MediumCNN maintains a steady ~52 W compute plateau, SmallCNN stabilizes near ~47 W, DeepCNN oscillates between 45\u201355 W across residual stage transitions, and MLP stays below 35 W. Across all 100 training and 100 inference runs (Fig. 4(c)), trapezoidal NVML energy agrees with P_avg \u00b7 T to R\u00b2 = 0.99999 (mean diff 0.171% train, 0.220% infer; max 2.240%). CodeCarbon correlates closely with NVML (r = 0.9960 train) while reporting 2.45\u00d7 higher mean training energy because it adds CPU and RAM power estimates; isolating CodeCarbon's GPU component alone (7,256.4 J vs. NVML 7,131.1 J for MediumCNN) agrees within 1.8%, while full-system CO2e spans 0.1771 g (MLP) to 1.8485 g (DeepCNN)."
    )

    add_continuous_section(doc, cols=1)
    add_ieee_figure(
        doc,
        FIGURES_DIR / "fig4_power_energy_validation.png",
        "Fig. 4. Power telemetry and cross-tool validation: (a) instantaneous training GPU power traces P(t) at n = 50,000 (seed 42), (b) 10\u00d7 inference power traces, (c) trapezoidal E_NVML vs. P_avg \u00b7 T verification across all 200 profiled phases (R\u00b2 = 0.99999), and (d) NVML GPU energy vs. CodeCarbon CPU/GPU/RAM breakdown and CO2e emissions at n = 50,000.",
        5.90,
    )
    add_continuous_section(doc, cols=2)

    add_ieee_subsection(doc, "G", "Paired Statistical Significance Analysis")
    add_body_para(
        doc,
        "Table VI reports paired 5-seed statistical comparisons across key architecture pairs at n = 50,000. Despite N = 5 seeds (exact Wilcoxon minimum p = 0.0625), large paired effect sizes yield decisive Holm\u2013Bonferroni significance: MediumCNN outperforms MLP (+29.56 pp, p_Holm = 3.43e-8, d_z = +76.97), SmallCNN (+29.29 pp, p_Holm = 3.43e-8, d_z = +80.47), and DeepCNN (+2.31 pp, p_Holm = 1.44e-4, d_z = +7.55). SmallCNN's higher training energy over MLP (+784.9 J, p_Holm = 8.84e-5, d_z = +10.17) and MediumCNN's step over SmallCNN (+6,032.0 J, p_Holm = 1.27e-5, d_z = +17.50) are strongly significant, whereas DeepCNN vs. MediumCNN differences in training energy (+1,687.3 J, p_t = 0.1406) and inference energy (\u22127.01 J, p_t = 0.3749) are non-significant due to laptop thermal variance."
    )

    add_continuous_section(doc, cols=1)
    selected_stat_keys = {
        ("test_accuracy_pct", "SmallCNN - MLP"),
        ("test_accuracy_pct", "MediumCNN - MLP"),
        ("test_accuracy_pct", "MediumCNN - SmallCNN"),
        ("test_accuracy_pct", "DeepCNN - MediumCNN"),
        ("train_energy_nvml_j", "SmallCNN - MLP"),
        ("train_energy_nvml_j", "MediumCNN - SmallCNN"),
        ("train_energy_nvml_j", "DeepCNN - MediumCNN"),
        ("infer_1x_energy_nvml_j", "SmallCNN - MLP"),
        ("infer_1x_energy_nvml_j", "MediumCNN - SmallCNN"),
        ("infer_1x_energy_nvml_j", "DeepCNN - MediumCNN"),
    }
    t6_rows = []
    for row in stat_tests:
        if (row["metric"], row["pair"]) in selected_stat_keys:
            is_j = "energy" in row["metric"]
            diff_v = float(row["mean_diff_b_minus_a"])
            ci_l = float(row["ci95_low"])
            ci_h = float(row["ci95_high"])
            diff_s = f"{diff_v:+.1f}" if (is_j and "train" in row["metric"]) else f"{diff_v:+.2f}"
            ci_s = f"[{ci_l:+.1f}, {ci_h:+.1f}]" if (is_j and "train" in row["metric"]) else f"[{ci_l:+.2f}, {ci_h:+.2f}]"
            pt = float(row["p_ttest"])
            ph = float(row["p_holm_ttest"])
            pt_s = f"{pt:.4f}" if pt >= 1e-3 else f"{pt:.2e}"
            ph_s = f"{ph:.4f}" if ph >= 1e-3 else f"{ph:.2e}"
            t6_rows.append([
                row["metric_label"],
                row["pair"],
                diff_s,
                ci_s,
                pt_s,
                ph_s,
                f"{float(row['p_wilcoxon']):.4f}",
                f"{float(row['cohen_dz']):+.2f}",
            ])
    add_ieee_table(
        doc,
        "TABLE VI. SELECTED PAIRED 5-SEED STATISTICAL SIGNIFICANCE TESTS AT n = 50,000 (TWO-SIDED PAIRED t-TEST, HOLM\u2013BONFERRONI, WILCOXON MIN p = 0.0625, COHEN'S d_z)",
        ["Metric", "Pair (B \u2212 A)", "Diff", "95% CI", "p_t", "p_Holm", "p_Wilc", "d_z"],
        t6_rows,
        [1.35, 1.35, 0.65, 1.25, 0.68, 0.68, 0.65, 0.64],
        font_size=7.0,
    )
    add_continuous_section(doc, cols=2)

    add_ieee_subsection(doc, "H", "Green AI Ablations: FP16 AMP and CPU vs. GPU Inference")
    add_body_para(
        doc,
        "Tables VII and VIII and Fig. 5 present our Green AI ablations. On MediumCNN, FP16 AMP preserves accuracy (+0.08 pp, 87.31% vs. 87.24%, p_t = 0.2721) while cutting peak VRAM by 39.3% (312.4 \u2192 189.7 MB), training time by 30.9% (138.20 \u2192 95.44 s, p_t = 0.0175), training NVML energy by 35.4% (7,131.1 \u2192 4,607.4 J, p_t = 0.0040, d_z = \u22122.67), CO2e by 21.8%, and inference NVML energy by 50.1% (45.29 \u2192 22.59 J, p_t = 0.0032). On DeepCNN, AMP cuts VRAM by 40.8% (350.5 \u2192 207.4 MB) yet GradScaler/autocast overhead across 20 narrow residual layers increases training time (+39.4%, p_t = 0.0783); remarkably, DeepCNN training NVML energy STILL drops \u221231.3% (8,818.4 \u2192 6,055.8 J, p_t = 0.0233) due to lower average GPU power draw. Meanwhile, GPU inference outperforms i7-13650HX CPU execution by 5.66\u00d7\u201341.58\u00d7 in speed and reduces CodeCarbon system energy by 2.46\u00d7\u201316.60\u00d7."
    )

    add_continuous_section(doc, cols=1)
    keep_amp_metrics = {
        "test_accuracy_pct", "train_wall_time_s", "train_peak_vram_allocated_mb",
        "train_energy_nvml_j", "train_codecarbon_co2_g", "infer_energy_nvml_j",
    }
    t7_rows = []
    for row in amp_summary:
        if row["metric"] not in keep_amp_metrics:
            continue
        m_key = row["metric"]
        digs = 4 if "co2" in m_key else (1 if ("vram" in m_key or "train_energy" in m_key) else 2)
        fp32_s = f"{float(row['fp32_mean']):.{digs}f} \u00b1 {float(row['fp32_std']):.{digs}f}"
        amp_s = f"{float(row['fp16_amp_mean']):.{digs}f} \u00b1 {float(row['fp16_amp_std']):.{digs}f}"
        if row["delta_kind"] == "pp":
            delta_s = f"{float(row['paired_diff_amp_minus_fp32']):+.2f} pp"
        else:
            delta_s = f"{float(row['rel_change_pct']):+.1f}% ({float(row['fp32_over_fp16_ratio']):.2f}\u00d7)"
        pt = float(row["p_ttest"])
        pt_s = "<1e-4" if pt == 0.0 else (f"{pt:.4f}" if pt >= 1e-3 else f"{pt:.2e}")
        dz = float(row["cohen_dz"])
        dz_s = "const" if (dz == float("inf") or dz == float("-inf")) else f"{dz:+.2f}"
        t7_rows.append([row["model"], row["metric_label"], fp32_s, amp_s, delta_s, pt_s, dz_s])

    add_ieee_table(
        doc,
        "TABLE VII. PAIRED FP32 VS. FP16 MIXED PRECISION (AMP) ABLATION AT n = 50,000 (MEAN \u00b1 STD ACROSS 5 SEEDS)",
        ["Model", "Metric", "FP32", "FP16 AMP", "Delta", "p_t", "d_z"],
        t7_rows,
        [0.82, 1.50, 1.15, 1.15, 1.28, 0.70, 0.65],
        font_size=7.0,
    )

    t8_rows = []
    for row in cpu_gpu_summary:
        t8_rows.append([
            row["model"],
            f"{float(row['cpu_infer_1x_s_mean']):.3f} \u00b1 {float(row['cpu_infer_1x_s_std']):.3f}",
            f"{float(row['gpu_infer_1x_s_mean']):.3f} \u00b1 {float(row['gpu_infer_1x_s_std']):.3f}",
            f"{float(row['gpu_speedup_x']):.2f}\u00d7",
            f"{float(row['cpu_cc_energy_j_mean']):.2f} \u00b1 {float(row['cpu_cc_energy_j_std']):.2f}",
            f"{float(row['gpu_cc_energy_j_mean']):.2f} \u00b1 {float(row['gpu_cc_energy_j_std']):.2f}",
            f"{float(row['cpu_over_gpu_cc_energy_ratio']):.2f}\u00d7",
        ])
    add_ieee_table(
        doc,
        "TABLE VIII. CPU (i7-13650HX) VS. GPU (RTX 4050) 10,000-IMAGE INFERENCE TIME AND CODECARBON ENERGY (MEAN \u00b1 STD)",
        ["Model", "CPU T (s)", "GPU T (s)", "Speedup", "CPU E_CC (J)", "GPU E_CC (J)", "E Ratio"],
        t8_rows,
        [0.95, 1.15, 1.10, 0.80, 1.25, 1.15, 0.85],
        font_size=7.0,
    )
    add_ieee_figure(
        doc,
        FIGURES_DIR / "fig5_green_ai_ablations.png",
        "Fig. 5. Green AI ablations (5-seed means \u00b1 1 std): (a) FP16 AMP relative cost vs. FP32 baseline (100%) on MediumCNN and DeepCNN at n = 50,000, and (b) CPU (i7-13650HX) vs. GPU (RTX 4050) 10,000-image inference time and CodeCarbon system energy (log scale).",
        6.25,
    )
    add_continuous_section(doc, cols=2)

    # Section VI: Conclusion and Future Work
    add_ieee_section(doc, "VI", "Conclusion and Future Work")
    add_body_para(
        doc,
        "This study presented a multi-seed, hardware-grounded empirical complexity analysis of four deep learning architectures on CIFAR-10 across five dataset scales, integrating formal Big-O analysis with separate training and inference profiling of time, RAM, VRAM, NVML GPU energy, and CodeCarbon CO2e emissions. Our experiments confirm near-linear training time and energy scaling (\u03b1 \u2208 [0.885, 1.151]), dataset-size-invariant peak VRAM determined by 4P + B \u00b7 A_tot, sublinear accuracy returns (\u03b1 \u2264 0.145), and 99.999% linear agreement between trapezoidal NVML integration and P_avg \u00b7 T. Paired 5-seed statistical testing (p_Holm \u2264 1.44e-4, Cohen's d_z) validates two architectural inversions showing that FLOPs, spatial weight reuse, and sequential kernel dispatch\u2014rather than parameter count\u2014govern energy consumption, and that MediumCNN (87.24%, 7,131.1 J) Pareto-dominates DeepCNN (84.92%, 8,818.4 J). Moreover, Green AI ablations demonstrate that FP16 AMP slashes MediumCNN peak VRAM by 39.3% and GPU energy by 35.4% without accuracy loss, while RTX 4050 inference saves 2.46\u00d7\u201316.60\u00d7 system energy over CPU execution.",
        indent=False,
    )
    add_body_para(
        doc,
        "Future work will extend this controlled benchmark along four directions: (i) evaluating post-training INT8 quantization and structured pruning to quantify energy-delay product reductions on Ada Lovelace GPUs, (ii) testing longer cosine schedules with spatial augmentations to determine whether DeepCNN narrows its accuracy\u2013energy deficit at 100+ epochs, (iii) incorporating direct CPU RAPL energy telemetry alongside NVML to eliminate host TDP modeling approximations, and (iv) extending the unified scaling and AMP framework to Vision Transformers on higher-resolution datasets."
    )

    # References
    add_ieee_section(doc, "", "References")
    # Fix header text from ". REFERENCES" to "REFERENCES"
    doc.paragraphs[-1].runs[0].text = "REFERENCES"
    for ref in IEEE_REFERENCES:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
        p.paragraph_format.left_indent = Inches(0.22)
        p.paragraph_format.first_line_indent = Inches(-0.22)
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(2.0)
        p.paragraph_format.line_spacing = 1.04
        add_run_styled(p, ref, size=8.0)

    DOCX_PATH.parent.mkdir(parents=True, exist_ok=True)
    doc.save(str(DOCX_PATH))
    return DOCX_PATH


# ---------------------------------------------------------------------------
# PDF generation: Word COM primary + ReportLab two-column fallback
# ---------------------------------------------------------------------------

def export_pdf_via_word_com(docx_path: Path, pdf_path: Path) -> bool:
    """Export DOCX to PDF using installed Microsoft Word via PowerShell COM."""
    ps_script = f"""
$ErrorActionPreference = 'Stop'
$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0
try {{
    $doc = $word.Documents.Open('{str(docx_path.resolve())}', $false, $true)
    $doc.SaveAs([ref]'{str(pdf_path.resolve())}', [ref]17)
    $doc.Close($false)
}} finally {{
    $word.Quit()
}}
"""
    try:
        res = subprocess.run(
            ["powershell", "-NoProfile", "-Command", ps_script],
            capture_output=True,
            text=True,
            timeout=120,
        )
        return res.returncode == 0 and pdf_path.exists() and pdf_path.stat().st_size > 10000
    except Exception:
        return False


def export_pdf_via_reportlab(
    env: dict[str, Any],
    summary: dict[tuple[str, int], dict[str, float]],
    pdf_path: Path,
) -> Path:
    """Crisp ReportLab two-column IEEE PDF fallback using BaseDocTemplate & Frames."""
    page_w, page_h = letter
    margin_lr = 0.625 * 72
    margin_tb = 0.75 * 72
    gutter = 0.25 * 72
    col_w = (page_w - 2 * margin_lr - gutter) / 2.0
    body_h = page_h - 2 * margin_tb

    first_top_h = 1.75 * 72
    first_col_h = body_h - first_top_h - 6

    frame_top = Frame(margin_lr, page_h - margin_tb - first_top_h, page_w - 2 * margin_lr, first_top_h, id="top", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    frame_p1_l = Frame(margin_lr, margin_tb, col_w, first_col_h, id="p1l", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    frame_p1_r = Frame(margin_lr + col_w + gutter, margin_tb, col_w, first_col_h, id="p1r", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)

    frame_l = Frame(margin_lr, margin_tb, col_w, body_h, id="l", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)
    frame_r = Frame(margin_lr + col_w + gutter, margin_tb, col_w, body_h, id="r", leftPadding=0, rightPadding=0, topPadding=0, bottomPadding=0)

    doc = BaseDocTemplate(
        str(pdf_path),
        pagesize=letter,
        pageTemplates=[
            PageTemplate(id="FirstPage", frames=[frame_top, frame_p1_l, frame_p1_r]),
            PageTemplate(id="TwoCol", frames=[frame_l, frame_r]),
        ],
    )

    st_title = ParagraphStyle("Title", fontName="Times-Bold", fontSize=18, leading=21, alignment=TA_CENTER, spaceAfter=6)
    st_auth = ParagraphStyle("Auth", fontName="Times-Roman", fontSize=10, leading=13, alignment=TA_CENTER, spaceAfter=8)
    st_sec = ParagraphStyle("Sec", fontName="Times-Bold", fontSize=10, leading=12, alignment=TA_CENTER, spaceBefore=8, spaceAfter=4)
    st_body = ParagraphStyle("Body", fontName="Times-Roman", fontSize=9.5, leading=11.2, alignment=TA_JUSTIFY, spaceAfter=3)
    st_ref = ParagraphStyle("Ref", fontName="Times-Roman", fontSize=8, leading=9.5, alignment=TA_JUSTIFY, leftIndent=14, firstLineIndent=-14, spaceAfter=2)

    story: list[Any] = [
        Paragraph("Empirical Complexity Analysis of Time, Memory, Energy, and Predictive Performance Across Deep Learning Architectures on CIFAR-10", st_title),
        Paragraph("Taha Sezer, Yunus Emre Sayın, Levent Memiş, Ahmet Çerkezoğlu, and Ahmed Ferid Hotalak<br/><i>Department of Computer Engineering, Istanbul Health and Technology University, Istanbul, Türkiye<br/>Email: {taha.sezer, yunus.sayin, levent.memis, ahmet.cerkezoglu, ahmet.hotalak}@istun.edu.tr</i>", st_auth),
        FrameBreak(),
        NextPageTemplate("TwoCol"),
        Paragraph("<b><i>Abstract</i></b>\u2014Controlled multi-dimensional complexity benchmark of MLP, SmallCNN, MediumCNN, and DeepCNN on CIFAR-10 across 5 dataset scales and 5 seeds (100 runs).", st_body),
        Paragraph("I. INTRODUCTION", st_sec),
        Paragraph("This fallback ReportLab rendering provides summary tables and figures; primary PDF output uses Word COM export for complete IEEE two-column fidelity.", st_body),
    ]

    rows = [["Model", "Acc (%)", "Train T (s)", "Train E (J)", "VRAM (MB)"]]
    for mdl in ["MLP", "SmallCNN", "MediumCNN", "DeepCNN"]:
        d = summary[(mdl, 50000)]
        rows.append([mdl, fmt_ms(d, "test_accuracy_pct", 2), fmt_ms(d, "train_wall_time_s", 2), fmt_ms(d, "train_energy_nvml_j", 1), fmt_ms(d, "train_peak_vram_allocated_mb", 1)])
    tbl = RLTable(rows, colWidths=[col_w * 0.22, col_w * 0.21, col_w * 0.19, col_w * 0.21, col_w * 0.17])
    tbl.setStyle(RLTableStyle([("FONTNAME", (0, 0), (-1, -1), "Times-Roman"), ("FONTSIZE", (0, 0), (-1, -1), 7), ("LINEABOVE", (0, 0), (-1, 0), 1, colors.black), ("LINEBELOW", (0, 0), (-1, 0), 0.7, colors.black), ("LINEBELOW", (0, -1), (-1, -1), 1, colors.black)]))
    story.append(tbl)
    story.append(Spacer(1, 6))
    for img_name in ["fig1_scaling_curves.png", "fig2_train_vs_infer_breakdown.png", "fig3_tradeoff_pareto.png", "fig4_power_energy_validation.png"]:
        story.append(RLImage(str(FIGURES_DIR / img_name), width=col_w, height=col_w * 0.68))
        story.append(Spacer(1, 4))
    story.append(Paragraph("REFERENCES", st_sec))
    for ref in IEEE_REFERENCES:
        story.append(Paragraph(ref, st_ref))

    doc.build(story)
    return pdf_path


def build_overleaf_bundle(zip_path: Path = OVERLEAF_ZIP_PATH) -> Path:
    """Package LaTeX sources, verified BibTeX, and figures into a self-contained Overleaf ZIP."""
    required_rel_paths = [
        "main.tex",
        "references.bib",
        "sections/related_work.tex",
        "sections/theory_complexity.tex",
    ]
    for idx in range(1, 6):
        for ext in ("pdf", "png"):
            rel = f"figures/fig{idx}_"
            matches = sorted(FIGURES_DIR.glob(f"fig{idx}_*.{ext}"))
            for m in matches:
                required_rel_paths.append(f"figures/{m.name}")

    zip_path.parent.mkdir(parents=True, exist_ok=True)
    added: set[str] = set()
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for rel in required_rel_paths:
            src = PAPER_DIR / rel
            if src.exists() and rel not in added:
                zf.write(src, arcname=rel)
                added.add(rel)

    # Verify every \input, \bibliography, and \includegraphics path resolves cleanly inside zip
    with zipfile.ZipFile(zip_path, "r") as zf:
        namelist = set(zf.namelist())
        tex_sources = [rel for rel in namelist if rel.endswith(".tex")]
        for tex_rel in tex_sources:
            txt = zf.read(tex_rel).decode("utf-8")
            for inp in re.findall(r"\\input\{([^}]+)\}", txt):
                target = inp if inp.endswith(".tex") else f"{inp}.tex"
                if target not in namelist:
                    raise FileNotFoundError(f"Missing \\input target in Overleaf zip: {target}")
            for bib in re.findall(r"\\bibliography\{([^}]+)\}", txt):
                target = bib if bib.endswith(".bib") else f"{bib}.bib"
                if target not in namelist:
                    raise FileNotFoundError(f"Missing \\bibliography target in Overleaf zip: {target}")
            for gfx in re.findall(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}", txt):
                if gfx not in namelist and not any(f"{gfx}.{e}" in namelist for e in ("pdf", "png")):
                    raise FileNotFoundError(f"Missing \\includegraphics target in Overleaf zip: {gfx}")
    return zip_path


def render_pdf_pages_to_png(pdf_path: Path, out_dir: Path, dpi: int = 150) -> list[Path]:
    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("page_*.png"):
        old.unlink()
    doc = pymupdf.open(str(pdf_path))
    rendered: list[Path] = []
    for idx, page in enumerate(doc, start=1):
        pix = page.get_pixmap(dpi=dpi)
        out_file = out_dir / f"page_{idx:02d}.png"
        pix.save(str(out_file))
        rendered.append(out_file)
    doc.close()
    return rendered


def main() -> None:
    parser = argparse.ArgumentParser(description="Build IEEE DOCX and PDF project reports.")
    parser.add_argument(
        "--backend",
        choices=["auto", "word", "reportlab"],
        default="auto",
        help="PDF export backend (default: auto = Word COM with ReportLab fallback).",
    )
    parser.add_argument(
        "--render-dir",
        type=Path,
        default=None,
        help="Optional directory to render PDF pages as PNGs via PyMuPDF.",
    )
    args = parser.parse_args()

    env = load_environment()
    summary = get_summary_lookup()
    scaling_fits = load_csv_rows(SUMMARY_DIR / "scaling_fits.csv")
    stat_tests = load_csv_rows(SUMMARY_DIR / "statistical_tests.csv")
    amp_summary = load_csv_rows(SUMMARY_DIR / "ablation_amp_summary.csv")
    cpu_gpu_summary = load_csv_rows(SUMMARY_DIR / "ablation_cpu_gpu_summary.csv")

    docx_out = build_docx(env, summary, scaling_fits, stat_tests, amp_summary, cpu_gpu_summary)
    print(f"Generated DOCX: {docx_out} ({docx_out.stat().st_size:,} bytes)")

    pdf_ok = False
    if args.backend in ("auto", "word"):
        pdf_ok = export_pdf_via_word_com(docx_out, PDF_PATH)
        if pdf_ok:
            print(f"Generated PDF via Word COM: {PDF_PATH} ({PDF_PATH.stat().st_size:,} bytes)")
        elif args.backend == "word":
            print("ERROR: Word COM PDF export failed.", file=sys.stderr)
            sys.exit(1)

    if not pdf_ok:
        export_pdf_via_reportlab(env, summary, PDF_PATH)
        print(f"Generated PDF via ReportLab fallback: {PDF_PATH} ({PDF_PATH.stat().st_size:,} bytes)")

    pdf_doc = pymupdf.open(str(PDF_PATH))
    print(f"PDF page count: {len(pdf_doc)}")
    pdf_doc.close()

    if args.render_dir is not None:
        pages = render_pdf_pages_to_png(PDF_PATH, args.render_dir)
        print(f"Rendered {len(pages)} PNG page previews to {args.render_dir}")

    zip_out = build_overleaf_bundle(OVERLEAF_ZIP_PATH)
    print(f"Generated Overleaf bundle: {zip_out} ({zip_out.stat().st_size:,} bytes)")


if __name__ == "__main__":
    main()
