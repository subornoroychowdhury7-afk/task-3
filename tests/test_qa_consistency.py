"""Automated QA checks verifying metric consistency, figure DPI, slide layout, and clean deliverables."""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd
from PIL import Image
from pptx import Presentation

ROOT = Path(__file__).resolve().parents[1]


def _extract_pptx_text(pptx_path: Path) -> tuple[str, list[str]]:
    prs = Presentation(pptx_path)
    chunks: list[str] = []
    errors: list[str] = []
    for s_idx, slide in enumerate(prs.slides, start=1):
        for sh in slide.shapes:
            if sh.left < 0 or sh.top < 0 or (sh.left + sh.width) > prs.slide_width + 5000 or (sh.top + sh.height) > prs.slide_height + 5000:
                errors.append(f"Slide {s_idx}: shape exceeds 16:9 bounds")
            if sh.has_text_frame:
                chunks.append(sh.text_frame.text)
                for para in sh.text_frame.paragraphs:
                    if para.font.size and para.font.size.pt < 18:
                        errors.append(f"Slide {s_idx}: para font {para.font.size.pt}pt < 18pt")
                    for run in para.runs:
                        if run.font.size and run.font.size.pt < 18:
                            errors.append(f"Slide {s_idx}: run font {run.font.size.pt}pt < 18pt")
            if sh.has_table:
                for row in sh.table.rows:
                    for cell in row.cells:
                        chunks.append(cell.text)
                        for para in cell.text_frame.paragraphs:
                            if para.font.size and para.font.size.pt < 18:
                                errors.append(f"Slide {s_idx}: table font {para.font.size.pt}pt < 18pt")
        if slide.has_notes_slide:
            chunks.append(slide.notes_slide.notes_text_frame.text)
    return "\n".join(chunks), errors


def test_metrics_match_readme_model_card_and_pptx() -> None:
    """Every headline figure in README, model_card, and PPTX must match reports/metrics/."""
    final = json.loads((ROOT / "reports/metrics/final_test_metrics.json").read_text(encoding="utf-8"))
    selection = json.loads((ROOT / "reports/metrics/model_selection_summary.json").read_text(encoding="utf-8"))
    audit = json.loads((ROOT / "reports/metrics/audit_summary.json").read_text(encoding="utf-8"))
    perm_df = pd.read_csv(ROOT / "reports/metrics/grouped_permutation_importance.csv")

    s_m = final["strict_protocol"]["final_model"]
    r_m = final["standard_protocol"]["final_model"]
    d_m = final["strict_protocol"]["dummy_majority_baseline"]
    gap = final["leakage_gap"]

    readme_txt = (ROOT / "README.md").read_text(encoding="utf-8")
    card_txt = (ROOT / "models/model_card.md").read_text(encoding="utf-8")
    pptx_txt, pptx_errors = _extract_pptx_text(ROOT / "reports/Cuisine_Classification_Presentation.pptx")

    assert not pptx_errors, f"PPTX layout errors: {pptx_errors}"

    # Exact metric strings expected in README and model card.
    exact_tokens = [
        f"{s_m['macro_f1']:.4f}",
        f"{s_m['macro_f1_ci95_low']:.4f}",
        f"{s_m['macro_f1_ci95_high']:.4f}",
        f"{s_m['accuracy']:.4f}",
        f"{s_m['balanced_accuracy']:.4f}",
        f"{s_m['weighted_f1']:.4f}",
        f"{s_m['top_3_accuracy']:.4f}",
        f"{s_m['without_other']['macro_f1']:.4f}",
        f"{r_m['macro_f1']:.4f}",
        f"{r_m['accuracy']:.4f}",
        f"{d_m['macro_f1']:.4f}",
        f"{d_m['accuracy']:.4f}",
        f"{gap['macro_f1_gap_pts']:.2f}",
        f"{gap['accuracy_gap_pts']:.2f}",
    ]
    for tok in exact_tokens:
        assert tok in readme_txt, f"Missing {tok} in README.md"
        assert tok in card_txt, f"Missing {tok} in models/model_card.md"

    # Check CV & permutation numbers in README.
    assert f"{selection['selected_cv_macro_f1']:.4f}" in readme_txt
    assert f"{perm_df.iloc[0]['macro_f1_drop_mean']:.4f}" in readme_txt
    assert f"{audit['shape']['rows']:,}" in readme_txt

    # Check headline values in PPTX.
    pptx_tokens = [
        f"{s_m['macro_f1']:.4f}",
        f"{s_m['accuracy']*100:.2f}%",
        f"{s_m['top_3_accuracy']*100:.2f}%",
        f"{gap['macro_f1_gap_pts']:.2f}",
        f"{selection['selected_cv_macro_f1']:.3f}",
        f"{perm_df.iloc[0]['macro_f1_drop_mean']:.3f}",
        f"{audit['shape']['rows']:,}",
    ]
    for tok in pptx_tokens:
        assert tok in pptx_txt, f"Missing {tok} in Presentation.pptx"


def test_all_figures_exist_and_meet_dpi_requirement() -> None:
    """All PNGs in reports/figures/ must be >= 200 DPI."""
    fig_dir = ROOT / "reports/figures"
    pngs = sorted(fig_dir.glob("*.png"))
    assert len(pngs) >= 8
    for png in pngs:
        with Image.open(png) as im:
            dpi = im.info.get("dpi", (0, 0))
            assert dpi[0] >= 200 and dpi[1] >= 200, f"{png.name} DPI {dpi} < 200"


def test_no_placeholder_or_todo_text_remains() -> None:
    """Repository deliverables must not contain TODO, FIXME, or placeholder markers."""
    pattern = re.compile(r"\b(TODO|FIXME|PLACEHOLDER|XXX)\b", re.IGNORECASE)
    files_to_scan = [
        ROOT / "README.md",
        ROOT / "models/model_card.md",
        ROOT / "docs/PROJECT_PLAN.md",
        *sorted((ROOT / "src/cuisine_clf").glob("*.py")),
    ]
    for path in files_to_scan:
        txt = path.read_text(encoding="utf-8")
        assert not pattern.search(txt), f"Found placeholder/TODO marker in {path}"
