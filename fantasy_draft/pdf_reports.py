from __future__ import annotations

from io import BytesIO
from typing import Iterable
from xml.sax.saxutils import escape

import numpy as np
import pandas as pd
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT
from reportlab.lib.pagesizes import landscape, letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)


NAVY = colors.HexColor("#14243A")
INK = colors.HexColor("#24364B")
BLUE = colors.HexColor("#2F6BFF")
TEAL = colors.HexColor("#00A896")
AMBER = colors.HexColor("#F3A712")
RED = colors.HexColor("#D1495B")
PURPLE = colors.HexColor("#7656D6")
MUTED = colors.HexColor("#62748A")
LINE = colors.HexColor("#D9E2EC")
PALE = colors.HexColor("#F4F7FA")
WHITE = colors.white

TIER_COLORS = [BLUE, TEAL, PURPLE, AMBER, RED, colors.HexColor("#607D8B")]
POSITION_ORDER = ("QB", "RB", "WR", "TE")


def _styles():
    base = getSampleStyleSheet()
    return {
        "title": ParagraphStyle(
            "ReportTitle",
            parent=base["Title"],
            fontName="Helvetica-Bold",
            fontSize=23,
            leading=27,
            textColor=NAVY,
            alignment=TA_LEFT,
            spaceAfter=5,
        ),
        "subtitle": ParagraphStyle(
            "ReportSubtitle",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=9,
            leading=13,
            textColor=MUTED,
            spaceAfter=12,
        ),
        "section": ParagraphStyle(
            "ReportSection",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=13,
            leading=16,
            textColor=NAVY,
            spaceBefore=8,
            spaceAfter=6,
        ),
        "tier": ParagraphStyle(
            "TierHeading",
            parent=base["Heading3"],
            fontName="Helvetica-Bold",
            fontSize=11,
            leading=14,
            textColor=WHITE,
            leftIndent=7,
            spaceBefore=0,
            spaceAfter=0,
        ),
        "body": ParagraphStyle(
            "ReportBody",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=8.2,
            leading=11,
            textColor=INK,
        ),
        "small": ParagraphStyle(
            "ReportSmall",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=7.1,
            leading=9,
            textColor=INK,
        ),
        "small_center": ParagraphStyle(
            "ReportSmallCenter",
            parent=base["BodyText"],
            fontName="Helvetica",
            fontSize=7.1,
            leading=9,
            alignment=TA_CENTER,
            textColor=INK,
        ),
        "note": ParagraphStyle(
            "ReportNote",
            parent=base["BodyText"],
            fontName="Helvetica-Oblique",
            fontSize=7.4,
            leading=10,
            textColor=MUTED,
        ),
    }


def _paragraph(value: object, style: ParagraphStyle) -> Paragraph:
    if value is None or pd.isna(value):
        text = "-"
    else:
        text = str(value)
    return Paragraph(escape(text), style)


def _number(value: object, digits: int = 1, suffix: str = "") -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "-"
    if not np.isfinite(number):
        return "-"
    return f"{number:.{digits}f}{suffix}"


def _integer(value: object) -> str:
    try:
        number = float(value)
    except (TypeError, ValueError):
        return "-"
    if not np.isfinite(number):
        return "-"
    return f"{int(round(number))}"


def _page_decorator(report_name: str):
    def draw(canvas, doc):
        canvas.saveState()
        width, height = landscape(letter)
        canvas.setFillColor(NAVY)
        canvas.rect(0, height - 0.23 * inch, width, 0.23 * inch, stroke=0, fill=1)
        canvas.setStrokeColor(LINE)
        canvas.line(doc.leftMargin, 0.37 * inch, width - doc.rightMargin, 0.37 * inch)
        canvas.setFont("Helvetica", 7)
        canvas.setFillColor(MUTED)
        canvas.drawString(
            doc.leftMargin,
            0.2 * inch,
            "Distracted Dad's Fantasy Football Guide - decision support, not a guarantee",
        )
        canvas.drawRightString(
            width - doc.rightMargin,
            0.2 * inch,
            f"{report_name} | Page {doc.page}",
        )
        canvas.restoreState()

    return draw


def _summary_cards(items: Iterable[tuple[str, str]], styles: dict[str, ParagraphStyle]) -> Table:
    cells = []
    for label, value in items:
        cells.append(
            [
                Paragraph(f"<b>{escape(str(value))}</b>", ParagraphStyle(
                    f"CardValue{label}", parent=styles["body"], fontSize=14, leading=16, textColor=NAVY,
                )),
                Paragraph(escape(label.upper()), ParagraphStyle(
                    f"CardLabel{label}", parent=styles["small"], fontSize=6.6, textColor=MUTED,
                )),
            ]
        )
    table = Table([cells], colWidths=[2.18 * inch] * len(cells), hAlign="LEFT")
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), PALE),
                ("BOX", (0, 0), (-1, -1), 0.5, LINE),
                ("INNERGRID", (0, 0), (-1, -1), 0.5, LINE),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )
    return table


def _base_document(buffer: BytesIO, title: str) -> SimpleDocTemplate:
    return SimpleDocTemplate(
        buffer,
        pagesize=landscape(letter),
        rightMargin=0.38 * inch,
        leftMargin=0.38 * inch,
        topMargin=0.42 * inch,
        bottomMargin=0.48 * inch,
        title=title,
        author="Distracted Dad's Fantasy Football Guide",
        subject="Fantasy football draft research",
    )


def _tier_color(value: object) -> colors.Color:
    try:
        index = max(int(float(value)), 1) - 1
    except (TypeError, ValueError):
        index = 0
    return TIER_COLORS[index % len(TIER_COLORS)]


def _ranking_tier_table(
    tier_frame: pd.DataFrame,
    *,
    tier_value: object,
    tier_label: str,
    tier_meta: str,
    styles: dict[str, ParagraphStyle],
    position_view: bool,
) -> Table:
    tier_color = _tier_color(tier_value)
    if position_view:
        headers = ["OVR", "P#", "PLAYER", "TEAM", "P-T", "CONS", "SPREAD", "BEST", "WORST", "SRC"]
        widths = [0.42, 0.42, 2.75, 0.48, 0.42, 0.58, 0.62, 0.54, 0.58, 0.42]
        label_span_end = 3
        rows = [
            [
                Paragraph(escape(tier_label), styles["tier"]),
                "",
                "",
                "",
                Paragraph(
                    escape(tier_meta),
                    ParagraphStyle("PositionTierMeta", parent=styles["small"], textColor=WHITE),
                ),
                "",
                "",
                "",
                "",
                "",
            ],
            headers,
        ]
        for _, row in tier_frame.iterrows():
            rows.append(
                [
                    _integer(row.get("aggregate_rank")),
                    _integer(row.get("position_rank")),
                    _paragraph(row.get("player"), styles["small"]),
                    _paragraph(row.get("team"), styles["small_center"]),
                    _integer(row.get("position_tier")),
                    _number(row.get("consensus_rank"), 1),
                    _number(row.get("rank_std"), 1),
                    _number(row.get("best_rank"), 0),
                    _number(row.get("worst_rank"), 0),
                    _integer(row.get("sources")),
                ]
            )
    else:
        headers = ["OVR", "P#", "PLAYER", "POS", "TEAM", "O-T", "P-T", "CONS", "SPREAD", "BEST", "WORST", "SRC"]
        widths = [0.42, 0.42, 2.55, 0.42, 0.48, 0.40, 0.40, 0.58, 0.62, 0.54, 0.58, 0.42]
        label_span_end = 4
        rows = [
            [
                Paragraph(escape(tier_label), styles["tier"]),
                "",
                "",
                "",
                "",
                Paragraph(
                    escape(tier_meta),
                    ParagraphStyle("OverallTierMeta", parent=styles["small"], textColor=WHITE),
                ),
                "",
                "",
                "",
                "",
                "",
                "",
            ],
            headers,
        ]
        for _, row in tier_frame.iterrows():
            rows.append(
                [
                    _integer(row.get("aggregate_rank")),
                    _integer(row.get("position_rank")),
                    _paragraph(row.get("player"), styles["small"]),
                    _paragraph(row.get("position"), styles["small_center"]),
                    _paragraph(row.get("team"), styles["small_center"]),
                    _integer(row.get("tier")),
                    _integer(row.get("position_tier")),
                    _number(row.get("consensus_rank"), 1),
                    _number(row.get("rank_std"), 1),
                    _number(row.get("best_rank"), 0),
                    _number(row.get("worst_rank"), 0),
                    _integer(row.get("sources")),
                ]
            )

    table = Table(
        rows,
        colWidths=[width * inch for width in widths],
        repeatRows=2,
        hAlign="LEFT",
    )
    commands = [
        ("SPAN", (0, 0), (label_span_end, 0)),
        ("SPAN", (label_span_end + 1, 0), (-1, 0)),
        ("BACKGROUND", (0, 0), (-1, 0), tier_color),
        ("BACKGROUND", (0, 1), (-1, 1), NAVY),
        ("TEXTCOLOR", (0, 0), (-1, 1), WHITE),
        ("FONTNAME", (0, 1), (-1, 1), "Helvetica-Bold"),
        ("FONTSIZE", (0, 1), (-1, 1), 6.8),
        ("FONTNAME", (0, 2), (-1, -1), "Helvetica"),
        ("FONTSIZE", (0, 2), (-1, -1), 7.1),
        ("ALIGN", (0, 1), (1, -1), "CENTER"),
        ("ALIGN", (3, 1), (-1, -1), "CENTER"),
        ("ALIGN", (2, 1), (2, -1), "LEFT"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("BOX", (0, 0), (-1, 0), 0.35, tier_color),
        ("GRID", (0, 1), (-1, -1), 0.35, LINE),
        ("ROWBACKGROUNDS", (0, 2), (-1, -1), [WHITE, PALE]),
        ("TOPPADDING", (0, 0), (-1, 0), 5),
        ("BOTTOMPADDING", (0, 0), (-1, 0), 5),
        ("TOPPADDING", (0, 1), (-1, -1), 3.2),
        ("BOTTOMPADDING", (0, 1), (-1, -1), 3.2),
        ("LEFTPADDING", (0, 0), (-1, -1), 3),
        ("RIGHTPADDING", (0, 0), (-1, -1), 3),
    ]
    table.setStyle(TableStyle(commands))
    return table


def build_tiered_rankings_pdf(
    board: pd.DataFrame,
    *,
    season: int,
    scoring: str,
    league_teams: int,
    source_names: Iterable[str],
) -> bytes:
    """Render a tiered aggregate board as a polished, draft-day PDF."""

    if board.empty:
        raise ValueError("Tiered rankings PDF needs at least one player.")
    required = {"aggregate_rank", "player", "position", "consensus_rank", "tier"}
    missing = required - set(board.columns)
    if missing:
        raise ValueError(f"Tiered rankings PDF is missing: {', '.join(sorted(missing))}")

    data = board.copy()
    if not {"position_rank", "position_tier", "position_tier_label"}.issubset(data.columns):
        from .assessments import add_position_tiers

        data = add_position_tiers(data, max_tier_size=max(int(league_teams), 3))
    data = data.sort_values(["tier", "aggregate_rank"], na_position="last")
    source_names = [str(name) for name in source_names]
    styles = _styles()
    buffer = BytesIO()
    doc = _base_document(buffer, f"{season} Tiered Aggregate Rankings")
    story = [
        Paragraph(f"{season} Tiered Aggregate Rankings", styles["title"]),
        Paragraph(
            f"{escape(scoring)} scoring | {league_teams}-team league | Sources: "
            f"{escape(', '.join(source_names) if source_names else 'uploaded rankings')}",
            styles["subtitle"],
        ),
        _summary_cards(
            [
                ("Players", f"{len(data):,}"),
                ("Tiers", f"{data['tier'].nunique():,}"),
                ("Sources", f"{len(source_names):,}"),
                (
                    "Median coverage",
                    _number(pd.to_numeric(data.get("sources"), errors="coerce").median(), 1),
                ),
            ],
            styles,
        ),
        Spacer(1, 0.11 * inch),
        Paragraph(
            "How to use this board: treat players inside a tier as broadly interchangeable. OVR/O-T are the "
            "overall rank and overall tier; P#/P-T are the independent rank and tier inside each position. "
            "Use source coverage and rank spread as confidence signals, then draft for roster construction. "
            "Tier boundaries are generated from meaningful gaps in the weighted aggregate, with guardrails "
            "against oversized tiers.",
            styles["body"],
        ),
        Spacer(1, 0.08 * inch),
    ]

    for tier_value, tier_frame in data.groupby("tier", sort=True, dropna=False):
        tier_number = _integer(tier_value)
        tier_label = (
            str(tier_frame["tier_label"].iloc[0])
            if "tier_label" in tier_frame and pd.notna(tier_frame["tier_label"].iloc[0])
            else f"Tier {tier_number}"
        )
        rank_start = _integer(tier_frame["aggregate_rank"].min())
        rank_end = _integer(tier_frame["aggregate_rank"].max())
        table = _ranking_tier_table(
            tier_frame,
            tier_value=tier_value,
            tier_label=tier_label,
            tier_meta=f"Overall ranks {rank_start}-{rank_end} | {len(tier_frame)} players | P# and P-T are position-based",
            styles=styles,
            position_view=False,
        )
        story.extend([table, Spacer(1, 0.12 * inch)])

    story.extend(
        [
            Spacer(1, 0.05 * inch),
            Paragraph(
                "CONS is weighted consensus rank. SPREAD is the standard deviation across sources. "
                "A wide spread or low source count means the market is less settled. Rankings can change "
                "quickly with injuries, depth-chart moves, and preseason news.",
                styles["note"],
            ),
        ]
    )

    story.extend(
        [
            PageBreak(),
            Paragraph("Position-Specific Rankings", styles["title"]),
            Paragraph(
                "Each positional board is re-ranked and re-tiered independently from the same weighted aggregate. "
                "Use these pages for roster construction and positional runs; use OVR to compare players across positions.",
                styles["subtitle"],
            ),
        ]
    )
    available_positions = [position for position in POSITION_ORDER if data["position"].astype(str).eq(position).any()]
    for position_index, position in enumerate(available_positions):
        if position_index:
            story.append(PageBreak())
        position_frame = data[data["position"].astype(str).eq(position)].sort_values(
            ["position_tier", "position_rank", "aggregate_rank"], na_position="last"
        )
        story.extend(
            [
                Paragraph(f"{position} Rankings", styles["section"]),
                Paragraph(
                    f"{len(position_frame)} {position} players | tiers are based only on gaps within the {position} pool.",
                    styles["note"],
                ),
                Spacer(1, 0.07 * inch),
            ]
        )
        for position_tier, tier_frame in position_frame.groupby("position_tier", sort=True, dropna=False):
            tier_label = (
                str(tier_frame["position_tier_label"].iloc[0])
                if tier_frame["position_tier_label"].notna().any()
                else f"{position} Tier {_integer(position_tier)}"
            )
            position_start = _integer(tier_frame["position_rank"].min())
            position_end = _integer(tier_frame["position_rank"].max())
            overall_start = _integer(tier_frame["aggregate_rank"].min())
            overall_end = _integer(tier_frame["aggregate_rank"].max())
            table = _ranking_tier_table(
                tier_frame,
                tier_value=position_tier,
                tier_label=tier_label,
                tier_meta=(
                    f"{position} ranks {position_start}-{position_end} | overall ranks "
                    f"{overall_start}-{overall_end} | {len(tier_frame)} players"
                ),
                styles=styles,
                position_view=True,
            )
            story.extend([table, Spacer(1, 0.12 * inch)])
    decorator = _page_decorator("Tiered Rankings")
    doc.build(story, onFirstPage=decorator, onLaterPages=decorator)
    return buffer.getvalue()


def _category_color(category: str) -> colors.Color:
    lowered = category.lower()
    if "upside" in lowered or "value" in lowered:
        return TEAL
    if "risk" in lowered or "fragile" in lowered:
        return RED
    if "established" in lowered or "anchor" in lowered:
        return BLUE
    if "watch" in lowered or "speculative" in lowered:
        return AMBER
    return colors.HexColor("#607D8B")


def build_risk_assessment_pdf(
    assessment: pd.DataFrame,
    *,
    season: int,
    scoring: str,
    source_names: Iterable[str],
    importance: pd.DataFrame | None = None,
    validation: pd.DataFrame | None = None,
) -> bytes:
    """Render aggregate-rank versus breakout-rating analysis as a PDF."""

    if assessment.empty:
        raise ValueError("Risk assessment PDF needs at least one matched player.")
    required = {"player", "position", "breakout_probability", "risk_category"}
    missing = required - set(assessment.columns)
    if missing:
        raise ValueError(f"Risk assessment PDF is missing: {', '.join(sorted(missing))}")

    data = assessment.copy()
    data["aggregate_rank"] = pd.to_numeric(data.get("aggregate_rank"), errors="coerce")
    if "position_rank" not in data:
        data["position_rank"] = data.groupby(data["position"].astype(str).str.upper())["aggregate_rank"].rank(
            method="first", na_option="keep"
        )
    data["position_rank"] = pd.to_numeric(data.get("position_rank"), errors="coerce")
    if "position_tier" not in data:
        data["position_tier"] = data.get("tier", pd.Series(pd.NA, index=data.index))
    data["position_tier"] = pd.to_numeric(data.get("position_tier"), errors="coerce")
    data["breakout_probability"] = pd.to_numeric(data["breakout_probability"], errors="coerce")
    data["risk_score"] = pd.to_numeric(data.get("risk_score"), errors="coerce")
    data["opportunity_score"] = pd.to_numeric(data.get("opportunity_score"), errors="coerce")
    data["_position_key"] = data["position"].astype(str).str.upper().str.strip()
    data["_position_order"] = data["_position_key"].map(
        {position: index for index, position in enumerate(POSITION_ORDER)}
    ).fillna(len(POSITION_ORDER))
    data = data.sort_values(
        ["_position_order", "_position_key", "risk_category", "opportunity_score", "aggregate_rank"],
        ascending=[True, True, True, False, True],
        na_position="last",
    )
    source_names = [str(name) for name in source_names]
    styles = _styles()
    buffer = BytesIO()
    doc = _base_document(buffer, f"{season} Breakout Risk and Opportunity Report")

    category_counts = data["risk_category"].fillna("Unclassified").value_counts()
    matched_count = int(data["breakout_probability"].notna().sum())
    story = [
        Paragraph(f"{season} Breakout Risk and Opportunity Report", styles["title"]),
        Paragraph(
            f"{escape(scoring)} scoring | Aggregate sources: "
            f"{escape(', '.join(source_names) if source_names else 'uploaded rankings')}",
            styles["subtitle"],
        ),
        _summary_cards(
            [
                ("Players assessed", f"{len(data):,}"),
                ("Model matches", f"{matched_count:,}"),
                ("Categories", f"{len(category_counts):,}"),
                ("Sources", f"{len(source_names):,}"),
            ],
            styles,
        ),
        Spacer(1, 0.11 * inch),
        Paragraph("Read this first", styles["section"]),
        Paragraph(
            "This report compares draft cost (aggregate rank) with the model's probability of a first "
            "starter-tier finish. A low breakout rating does not mean an established star is a bad player; "
            "the breakout target is designed for emerging players. Established producers are separated when "
            "prior-season context is available. Market and model percentiles are calculated independently "
            "inside QB, RB, WR, and TE pools. Use risk score to identify expensive positional uncertainty and "
            "opportunity score to identify later players whose modeled upside exceeds position-specific market cost. "
            "These estimates are not injury forecasts or guarantees; re-check health, depth chart, and role before drafting.",
            styles["body"],
        ),
        Spacer(1, 0.08 * inch),
    ]

    position_rows = [["POS", "PLAYERS", "MODEL MATCHES", "HIGH RISK", "HIGH OPPORTUNITY", "ESTABLISHED"]]
    available_positions = [
        position for position in POSITION_ORDER if data["_position_key"].eq(position).any()
    ]
    for position in available_positions:
        position_frame = data[data["_position_key"].eq(position)]
        established = position_frame.get("is_established", pd.Series(False, index=position_frame.index))
        established = established.fillna(False).astype(bool)
        position_rows.append(
            [
                position,
                f"{len(position_frame):,}",
                f"{int(position_frame['breakout_probability'].notna().sum()):,}",
                f"{int(position_frame['risk_score'].ge(50).sum()):,}",
                f"{int(position_frame['opportunity_score'].ge(50).sum()):,}",
                f"{int(established.sum()):,}",
            ]
        )
    position_table = Table(
        position_rows,
        colWidths=[0.7 * inch, 1.0 * inch, 1.35 * inch, 1.0 * inch, 1.45 * inch, 1.05 * inch],
        repeatRows=1,
        hAlign="LEFT",
    )
    position_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                ("TEXTCOLOR", (0, 0), (-1, 0), WHITE),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 7),
                ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                ("GRID", (0, 0), (-1, -1), 0.35, LINE),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [WHITE, PALE]),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.extend(
        [
            Paragraph("Position snapshot", styles["section"]),
            position_table,
            Spacer(1, 0.12 * inch),
        ]
    )

    summary_rows = [["CATEGORY", "PLAYERS", "SHARE", "INTERPRETATION"]]
    category_guidance = {
        "upside": "Model is more optimistic than draft cost; investigate role and health.",
        "risk": "Draft cost is stronger than modeled breakout evidence; demand a discount.",
        "established": "Breakout model is secondary because the player has already produced.",
        "watch": "Mixed or limited evidence; keep on the queue and monitor news.",
        "speculative": "Low-cost outcome with limited modeled evidence.",
    }
    for category, count in category_counts.items():
        lowered = str(category).lower()
        guidance = next(
            (text for key, text in category_guidance.items() if key in lowered),
            "Balanced market and model signal; use roster context as the tiebreaker.",
        )
        summary_rows.append(
            [
                _paragraph(category, styles["small"]),
                str(int(count)),
                _number(100 * count / len(data), 0, "%"),
                _paragraph(guidance, styles["small"]),
            ]
        )
    summary_table = Table(
        summary_rows,
        colWidths=[2.25 * inch, 0.7 * inch, 0.7 * inch, 6.1 * inch],
        repeatRows=1,
    )
    summary_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                ("TEXTCOLOR", (0, 0), (-1, 0), WHITE),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, 0), 7),
                ("ALIGN", (1, 1), (2, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("GRID", (0, 0), (-1, -1), 0.35, LINE),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [WHITE, PALE]),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.extend([summary_table, Spacer(1, 0.12 * inch)])

    if importance is not None and not importance.empty:
        story.append(Paragraph("What drove the model", styles["section"]))
        top_features = importance.head(10)
        feature_rows = [["FEATURE", "IMPORTANCE", "STABILITY"]]
        for _, row in top_features.iterrows():
            feature_rows.append(
                [
                    _paragraph(row.get("feature"), styles["small"]),
                    _number(row.get("importance"), 4),
                    _number(row.get("std"), 4),
                ]
            )
        feature_table = Table(feature_rows, colWidths=[5.6 * inch, 1.2 * inch, 1.2 * inch], repeatRows=1)
        feature_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                    ("TEXTCOLOR", (0, 0), (-1, 0), WHITE),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 7),
                    ("ALIGN", (1, 1), (-1, -1), "CENTER"),
                    ("GRID", (0, 0), (-1, -1), 0.35, LINE),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [WHITE, PALE]),
                    ("TOPPADDING", (0, 0), (-1, -1), 3.5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
                ]
            )
        )
        story.extend([feature_table, Spacer(1, 0.08 * inch)])

    if validation is not None and not validation.empty:
        latest = validation.sort_values("test_season").tail(1).iloc[0]
        story.append(
            Paragraph(
                "Latest walk-forward validation: "
                f"season {_integer(latest.get('test_season'))}, "
                f"ROC AUC {_number(latest.get('roc_auc'), 3)}, "
                f"average precision {_number(latest.get('average_precision'), 3)}, "
                f"base rate {_number(100 * float(latest.get('base_rate', np.nan)), 1, '%')}.",
                styles["note"],
            )
        )

    story.append(PageBreak())
    for position_index, position in enumerate(available_positions):
        if position_index:
            story.append(PageBreak())
        position_frame = data[data["_position_key"].eq(position)]
        story.extend(
            [
                Paragraph(f"{position} Risk and Opportunity Board", styles["title"]),
                Paragraph(
                    f"Every market percentile, model percentile, value gap, risk score, and opportunity score "
                    f"on this page is relative to the {position} pool. OVR/O-T are overall rank/tier; P#/P-T "
                    "are position rank/tier.",
                    styles["subtitle"],
                ),
            ]
        )
        for category, category_frame in position_frame.groupby("risk_category", sort=False, dropna=False):
            category_name = str(category) if pd.notna(category) else "Unclassified"
            category_color = _category_color(category_name)
            rows = [
                [
                    Paragraph(escape(f"{position} | {category_name}"), styles["tier"]),
                    "",
                    "",
                    "",
                    "",
                    "",
                    Paragraph(
                        f"{len(category_frame)} players | position-relative scores",
                        ParagraphStyle("RiskCount", parent=styles["small"], textColor=WHITE),
                    ),
                    "",
                    "",
                    "",
                ],
                ["OVR", "P#", "PLAYER", "O-T", "P-T", "BREAKOUT", "GAP", "RISK", "OPP", "DRAFT NOTE"],
            ]
            for _, row in category_frame.iterrows():
                draft_note = row.get("recommendation")
                if pd.isna(draft_note) or not str(draft_note).strip():
                    draft_note = row.get("rationale")
                rows.append(
                    [
                        _integer(row.get("aggregate_rank")),
                        _integer(row.get("position_rank")),
                        _paragraph(row.get("player"), styles["small"]),
                        _integer(row.get("tier")),
                        _integer(row.get("position_tier")),
                        _number(100 * float(row.get("breakout_probability")), 0, "%")
                        if pd.notna(row.get("breakout_probability"))
                        else "-",
                        _number(row.get("value_gap"), 0),
                        _number(row.get("risk_score"), 0),
                        _number(row.get("opportunity_score"), 0),
                        _paragraph(draft_note, styles["small"]),
                    ]
                )
            table = Table(
                rows,
                colWidths=[
                    0.4 * inch,
                    0.4 * inch,
                    1.85 * inch,
                    0.4 * inch,
                    0.4 * inch,
                    0.65 * inch,
                    0.55 * inch,
                    0.48 * inch,
                    0.48 * inch,
                    4.3 * inch,
                ],
                repeatRows=2,
                hAlign="LEFT",
            )
            commands = [
                ("SPAN", (0, 0), (5, 0)),
                ("SPAN", (6, 0), (9, 0)),
                ("BACKGROUND", (0, 0), (-1, 0), category_color),
                ("BACKGROUND", (0, 1), (-1, 1), NAVY),
                ("TEXTCOLOR", (0, 0), (-1, 1), WHITE),
                ("FONTNAME", (0, 1), (-1, 1), "Helvetica-Bold"),
                ("FONTSIZE", (0, 1), (-1, 1), 6.7),
                ("FONTSIZE", (0, 2), (-1, -1), 7),
                ("ALIGN", (0, 1), (1, -1), "CENTER"),
                ("ALIGN", (3, 1), (8, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("BOX", (0, 0), (-1, 0), 0.35, category_color),
                ("GRID", (0, 1), (-1, -1), 0.35, LINE),
                ("ROWBACKGROUNDS", (0, 2), (-1, -1), [WHITE, PALE]),
                ("TOPPADDING", (0, 0), (-1, 0), 5),
                ("BOTTOMPADDING", (0, 0), (-1, 0), 5),
                ("TOPPADDING", (0, 1), (-1, -1), 3.2),
                ("BOTTOMPADDING", (0, 1), (-1, -1), 3.2),
                ("LEFTPADDING", (0, 0), (-1, -1), 3),
                ("RIGHTPADDING", (0, 0), (-1, -1), 3),
            ]
            table.setStyle(TableStyle(commands))
            story.extend([table, Spacer(1, 0.12 * inch)])

    decorator = _page_decorator("Risk Assessment")
    doc.build(story, onFirstPage=decorator, onLaterPages=decorator)
    return buffer.getvalue()


def build_value_assessment_pdf(
    assessment: pd.DataFrame,
    *,
    season: int,
    scoring: str,
    source_names: Iterable[str],
    league_teams: int = 12,
    importance: pd.DataFrame | None = None,
    validation: pd.DataFrame | None = None,
    drivers: pd.DataFrame | None = None,
    case_study: pd.DataFrame | None = None,
    value_backtest_summary: pd.DataFrame | None = None,
    value_backtest_buckets: pd.DataFrame | None = None,
    value_backtest_rounds: pd.DataFrame | None = None,
) -> bytes:
    """Render the all-player market-versus-performance value report."""

    if assessment.empty:
        raise ValueError("Value assessment PDF needs at least one player.")
    required = {
        "player",
        "position",
        "predicted_ppg",
        "predicted_position_rank",
        "value_category",
    }
    missing = required - set(assessment.columns)
    if missing:
        raise ValueError(
            "Value assessment PDF is missing: " + ", ".join(sorted(missing))
        )

    data = assessment.copy()
    numeric_columns = (
        "aggregate_rank",
        "adp",
        "expected_draft_slot",
        "market_round",
        "model_round",
        "position_rank",
        "adp_position_rank",
        "expected_position_rank",
        "predicted_ppg",
        "prior_ppg",
        "predicted_ppg_change",
        "predicted_position_rank",
        "position_rank_value",
        "draft_slot_value",
        "probability_beat_expected_rank",
        "value_score",
        "team_prior_offense_rank",
        "sos_ease_rank",
        "sos_ease_percentile",
        "prediction_interval_low_80",
        "prediction_interval_high_80",
    )
    for column in numeric_columns:
        data[column] = pd.to_numeric(data.get(column), errors="coerce")
    data["_position_key"] = data["position"].astype(str).str.upper().str.strip()
    data["_position_order"] = data["_position_key"].map(
        {position: index for index, position in enumerate(POSITION_ORDER)}
    ).fillna(len(POSITION_ORDER))
    data = data.sort_values(
        ["_position_order", "aggregate_rank", "value_score", "player"],
        ascending=[True, True, False, True],
        na_position="last",
        kind="mergesort",
    )
    source_names = [str(name) for name in source_names]
    styles = _styles()
    buffer = BytesIO()
    doc = _base_document(buffer, f"{season} All-Round Draft Value Report")
    value_targets = int(
        data["value_category"].isin(["Round-plus value", "Value target"]).sum()
    )
    overdraft_risks = int(data["value_category"].eq("Overdraft risk").sum())
    matched = int(
        (data["predicted_ppg"].notna() & data["aggregate_rank"].notna()).sum()
    )
    story = [
        Paragraph(f"{season} All-Round Draft Value Report", styles["title"]),
        Paragraph(
            f"{escape(scoring)} scoring | {int(league_teams)} teams | Aggregate sources: "
            f"{escape(', '.join(source_names) if source_names else 'uploaded rankings')}",
            styles["subtitle"],
        ),
        _summary_cards(
            [
                ("Players assessed", f"{len(data):,}"),
                ("Market/model matches", f"{matched:,}"),
                ("Value targets", f"{value_targets:,}"),
                ("Overdraft risks", f"{overdraft_risks:,}"),
            ],
            styles,
        ),
        Spacer(1, 0.11 * inch),
        Paragraph("What value means", styles["section"]),
        Paragraph(
            "This report does not require a player's first starter-caliber season. Every quarterback, "
            "running back, wide receiver, and tight end can qualify. Separate position models project "
            "next-season PPR points per game from prior player production, NFL Next Gen Stats, prior-team "
            "offense, and the upcoming schedule graded against prior-season position fantasy points allowed. "
            "The market comparison asks whether that projection is likely to beat the PPG level implied by "
            "the player's aggregate position rank and expected draft slot. Positive EDGE means the model "
            "would select the player earlier than ADP, or weighted consensus when ADP is unavailable. BEAT "
            "centers at 50% when model and market agree and is scaled by chronological model error. It has not "
            "been calibrated on historical ADP and is not a betting probability or guarantee.",
            styles["body"],
        ),
        Spacer(1, 0.08 * inch),
        Paragraph("Data timing and interpretation", styles["section"]),
        Paragraph(
            "For target season Y, player and team performance comes from Y-1. Schedule opponents come from "
            "Y, but opponent difficulty is measured only with Y-1 results. Player effects and permutation "
            "importance describe model associations, not causes. Coaching, injuries, depth-chart changes, "
            "transactions, and role changes still require current football judgment. The target is weekly PPR "
            "scoring, so the 80% range describes scoring uncertainty but does not fully price season-long "
            "availability or injury risk. Position boards list only players with both a market cost and model "
            "score; the exported CSV retains unranked and unscored rows for follow-up.",
            styles["body"],
        ),
    ]

    categories = data["value_category"].fillna("Unclassified").value_counts()
    category_rows = [["CATEGORY", "PLAYERS", "SHARE", "DRAFT ACTION"]]
    category_actions = {
        "Round-plus value": "Model cost is at least one round earlier; target before consensus when appropriate.",
        "Value target": "Target at consensus cost or modestly ahead.",
        "Market aligned": "Draft near cost; use roster construction as the tiebreaker.",
        "Slight reach": "Prefer a small discount unless news improves the outlook.",
        "Overdraft risk": "Wait past consensus cost or choose a stronger value profile.",
        "Unranked value watch": "Track as a final-round or waiver target.",
        "No model score": "Use market rank and player-specific research.",
    }
    for category, count in categories.items():
        category_rows.append(
            [
                _paragraph(category, styles["small"]),
                str(int(count)),
                _number(100 * count / len(data), 0, "%"),
                _paragraph(
                    category_actions.get(
                        str(category),
                        "Monitor price, role, health, and depth-chart news.",
                    ),
                    styles["small"],
                ),
            ]
        )
    category_table = Table(
        category_rows,
        colWidths=[2.15 * inch, 0.72 * inch, 0.72 * inch, 6.1 * inch],
        repeatRows=1,
    )
    category_table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                ("TEXTCOLOR", (0, 0), (-1, 0), WHITE),
                ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                ("FONTSIZE", (0, 0), (-1, -1), 7),
                ("ALIGN", (1, 1), (2, -1), "CENTER"),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("GRID", (0, 0), (-1, -1), 0.35, LINE),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [WHITE, PALE]),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.extend(
        [Spacer(1, 0.1 * inch), Paragraph("Value categories", styles["section"]), category_table]
    )

    round_candidates = data[
        data["market_round"].notna()
        & data["aggregate_rank"].notna()
        & data["value_category"].isin(["Round-plus value", "Value target"])
    ].copy()
    if not round_candidates.empty:
        round_candidates = (
            round_candidates.sort_values(
                ["market_round", "value_score", "draft_slot_value", "player"],
                ascending=[True, False, False, True],
                kind="mergesort",
            )
            .groupby("market_round", sort=True, as_index=False)
            .head(1)
        )
        round_rows = [["ROUND", "ADP/COST", "PLAYER", "POS", "MKT", "MOD", "BEAT", "EDGE"]]
        for _, row in round_candidates.iterrows():
            round_rows.append(
                [
                    _integer(row.get("market_round")),
                    _number(row.get("expected_draft_slot"), 1),
                    _paragraph(row.get("player"), styles["small"]),
                    row.get("position"),
                    _integer(row.get("expected_position_rank")),
                    _integer(row.get("predicted_position_rank")),
                    _number(
                        100 * float(row.get("probability_beat_expected_rank")),
                        0,
                        "%",
                    )
                    if pd.notna(row.get("probability_beat_expected_rank"))
                    else "-",
                    _number(row.get("draft_slot_value"), 0),
                ]
            )
        round_table = Table(
            round_rows,
            colWidths=[0.62 * inch, 0.8 * inch, 3.1 * inch, 0.55 * inch, 0.55 * inch, 0.55 * inch, 0.7 * inch, 0.7 * inch],
            repeatRows=1,
            hAlign="LEFT",
        )
        round_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                    ("TEXTCOLOR", (0, 0), (-1, 0), WHITE),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 7),
                    ("ALIGN", (0, 0), (1, -1), "CENTER"),
                    ("ALIGN", (3, 0), (-1, -1), "CENTER"),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("GRID", (0, 0), (-1, -1), 0.35, LINE),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [WHITE, PALE]),
                    ("TOPPADDING", (0, 0), (-1, -1), 3.5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 3.5),
                ]
            )
        )
        story.extend(
            [
                PageBreak(),
                Paragraph("Best modeled values by expected draft round", styles["section"]),
                Paragraph(
                    "The strongest positive signal in each round. ADP/COST uses distinct ADP feeds when "
                    "available and weighted consensus otherwise.",
                    styles["note"],
                ),
                round_table,
            ]
        )

    if validation is not None and not validation.empty:
        story.extend([PageBreak(), Paragraph("Model Accuracy by Position", styles["title"])])
        story.append(
            Paragraph(
                "Metrics below average every chronological validation season. MAE and RMSE are PPR points "
                "per game; lower is better. Spearman measures ranking agreement; higher is better.",
                styles["subtitle"],
            )
        )
        summary = validation.groupby("position", as_index=False).agg(
            seasons=("test_season", "nunique"),
            players=("players", "sum"),
            mae=("mae", "mean"),
            rmse=("rmse", "mean"),
            r2=("r2", "mean"),
            spearman=("spearman", "mean"),
        )
        validation_rows = [["POS", "SEASONS", "PLAYERS", "MAE", "RMSE", "R2", "SPEARMAN"]]
        for _, row in summary.iterrows():
            validation_rows.append(
                [
                    row.get("position"),
                    _integer(row.get("seasons")),
                    _integer(row.get("players")),
                    _number(row.get("mae"), 2),
                    _number(row.get("rmse"), 2),
                    _number(row.get("r2"), 3),
                    _number(row.get("spearman"), 3),
                ]
            )
        validation_table = Table(
            validation_rows,
            colWidths=[0.7 * inch, 0.9 * inch, 1.0 * inch, 0.9 * inch, 0.9 * inch, 0.9 * inch, 1.1 * inch],
            repeatRows=1,
            hAlign="LEFT",
        )
        validation_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                    ("TEXTCOLOR", (0, 0), (-1, 0), WHITE),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 7.5),
                    ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                    ("GRID", (0, 0), (-1, -1), 0.35, LINE),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [WHITE, PALE]),
                    ("TOPPADDING", (0, 0), (-1, -1), 5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ]
            )
        )
        story.extend([validation_table, Spacer(1, 0.15 * inch)])

    if importance is not None and not importance.empty:
        if validation is None or validation.empty:
            story.extend([PageBreak(), Paragraph("Important Predictive Factors", styles["title"])])
        else:
            story.append(Paragraph("Important predictive factors", styles["section"]))
        story.append(
            Paragraph(
                "Importance is the increase in held-out PPG error after shuffling one input. Correlated "
                "features divide credit, and a positive value does not establish causation.",
                styles["subtitle"],
            )
        )
        feature_rows = [["POS", "FEATURE", "MAE INCREASE", "STD", "HELD-OUT SEASON"]]
        for position in POSITION_ORDER:
            top = importance[importance["position"].astype(str).eq(position)].head(3)
            for _, row in top.iterrows():
                feature_rows.append(
                    [
                        position,
                        _paragraph(row.get("feature"), styles["small"]),
                        _number(row.get("importance"), 3),
                        _number(row.get("std"), 3),
                        _integer(row.get("validation_season")),
                    ]
                )
        feature_table = Table(
            feature_rows,
            colWidths=[0.55 * inch, 5.7 * inch, 1.1 * inch, 0.8 * inch, 1.2 * inch],
            repeatRows=1,
        )
        feature_table.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                    ("TEXTCOLOR", (0, 0), (-1, 0), WHITE),
                    ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                    ("FONTSIZE", (0, 0), (-1, -1), 7),
                    ("ALIGN", (0, 0), (0, -1), "CENTER"),
                    ("ALIGN", (2, 1), (-1, -1), "CENTER"),
                    ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                    ("GRID", (0, 0), (-1, -1), 0.35, LINE),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [WHITE, PALE]),
                    ("TOPPADDING", (0, 0), (-1, -1), 3.2),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 3.2),
                ]
            )
        )
        story.append(feature_table)

    if value_backtest_summary is not None and not value_backtest_summary.empty:
        backtest = value_backtest_summary.iloc[0]
        base_hit_rate = pd.to_numeric(
            pd.Series([backtest.get("actual_hit_rate")]), errors="coerce"
        ).iloc[0]
        target_precision = pd.to_numeric(
            pd.Series([backtest.get("model_value_precision")]), errors="coerce"
        ).iloc[0]
        precision_delta = (
            float(target_precision) - float(base_hit_rate)
            if pd.notna(target_precision) and pd.notna(base_hit_rate)
            else np.nan
        )
        story.extend(
            [
                PageBreak(),
                Paragraph("2025 Retrospective ADP Value Check", styles["title"]),
                Paragraph(
                    "This development replay trained through 2024, scored the 2025 player pool, and compared "
                    "it with archived 12-team PPR Fantasy Football Calculator ADP. Joins use audited player "
                    "name plus position only; historical team and bye metadata are not used. It was not a "
                    "forecast published before the season.",
                    styles["subtitle"],
                ),
                _summary_cards(
                    [
                        ("Market players", _integer(backtest.get("market_players"))),
                        (
                            "Model coverage",
                            _number(100 * float(backtest.get("model_coverage")), 1, "%")
                            if pd.notna(backtest.get("model_coverage"))
                            else "-",
                        ),
                        (
                            "All-player hit rate",
                            _number(100 * float(base_hit_rate), 1, "%")
                            if pd.notna(base_hit_rate)
                            else "-",
                        ),
                        (
                            "Positive-edge precision",
                            _number(100 * float(target_precision), 1, "%")
                            if pd.notna(target_precision)
                            else "-",
                        ),
                    ],
                    styles,
                ),
                Spacer(1, 0.1 * inch),
                Paragraph("What the replay says", styles["section"]),
                Paragraph(
                    "A strict hit means the player finished at a better position rank than his preseason ADP "
                    "position rank. Positive model edges improved precision by "
                    f"{_number(100 * precision_delta, 1, ' percentage points')} versus all covered players. "
                    "That is a small one-season development result, not stable calibration. The current report "
                    "therefore presents BEAT as an uncalibrated likelihood proxy and keeps market price visible "
                    "instead of treating the model as an automatic draft instruction.",
                    styles["body"],
                ),
            ]
        )
        if value_backtest_buckets is not None and not value_backtest_buckets.empty:
            bucket_rows = [["MODEL GROUP", "PLAYERS", "HITS", "PRECISION", "MEAN MODEL EDGE", "MEAN ACTUAL EDGE"]]
            for _, row in value_backtest_buckets.iterrows():
                bucket_rows.append(
                    [
                        _paragraph(row.get("value_bucket"), styles["small"]),
                        _integer(row.get("players")),
                        _integer(row.get("hits")),
                        _number(100 * float(row.get("precision")), 1, "%")
                        if pd.notna(row.get("precision"))
                        else "-",
                        _number(row.get("mean_model_position_edge"), 1),
                        _number(row.get("mean_actual_position_edge"), 1),
                    ]
                )
            bucket_table = Table(
                bucket_rows,
                colWidths=[2.45 * inch, 0.75 * inch, 0.65 * inch, 0.95 * inch, 1.25 * inch, 1.25 * inch],
                repeatRows=1,
                hAlign="LEFT",
            )
            bucket_table.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                        ("TEXTCOLOR", (0, 0), (-1, 0), WHITE),
                        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                        ("FONTSIZE", (0, 0), (-1, -1), 7),
                        ("ALIGN", (1, 0), (-1, -1), "CENTER"),
                        ("GRID", (0, 0), (-1, -1), 0.35, LINE),
                        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [WHITE, PALE]),
                        ("TOPPADDING", (0, 0), (-1, -1), 4),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                    ]
                )
            )
            story.extend(
                [
                    Spacer(1, 0.1 * inch),
                    Paragraph("Value-score slices", styles["section"]),
                    bucket_table,
                ]
            )

        if value_backtest_rounds is not None and not value_backtest_rounds.empty:
            story.extend(
                [
                    PageBreak(),
                    Paragraph("2025 Value Results by Market Round", styles["title"]),
                    Paragraph(
                        "Round samples are small and uneven. Precision is shown to reveal where the development "
                        "signal worked or failed, not to justify round-specific guarantees.",
                        styles["subtitle"],
                    ),
                ]
            )
            backtest_round_rows = [["ROUND", "MARKET", "SCORED", "ALL HIT RATE", "VALUE TARGETS", "VALUE HITS", "VALUE PRECISION"]]
            for _, row in value_backtest_rounds.iterrows():
                backtest_round_rows.append(
                    [
                        _integer(row.get("market_round")),
                        _integer(row.get("market_players")),
                        _integer(row.get("scored_players")),
                        _number(100 * float(row.get("actual_hit_rate")), 1, "%")
                        if pd.notna(row.get("actual_hit_rate"))
                        else "-",
                        _integer(row.get("model_value_targets")),
                        _integer(row.get("model_value_hits")),
                        _number(100 * float(row.get("model_value_precision")), 1, "%")
                        if pd.notna(row.get("model_value_precision"))
                        else "-",
                    ]
                )
            backtest_round_table = Table(
                backtest_round_rows,
                colWidths=[0.7 * inch, 0.85 * inch, 0.85 * inch, 1.15 * inch, 1.15 * inch, 1.0 * inch, 1.25 * inch],
                repeatRows=1,
                hAlign="LEFT",
            )
            backtest_round_table.setStyle(
                TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                        ("TEXTCOLOR", (0, 0), (-1, 0), WHITE),
                        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
                        ("FONTSIZE", (0, 0), (-1, -1), 7.2),
                        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
                        ("GRID", (0, 0), (-1, -1), 0.35, LINE),
                        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [WHITE, PALE]),
                        ("TOPPADDING", (0, 0), (-1, -1), 4),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                    ]
                )
            )
            story.append(backtest_round_table)

    if case_study is not None and not case_study.empty:
        case = case_study.iloc[0]
        story.extend(
            [
                PageBreak(),
                Paragraph("Case Study: Jaxon Smith-Njigba, 2025", styles["title"]),
                Paragraph(
                    "A useful model is honest about both signal and error. This retrospective replay uses "
                    "only information available before the 2025 season, then compares the projection with "
                    "the observed result. It was not a forecast published before the season.",
                    styles["subtitle"],
                ),
                _summary_cards(
                    [
                        ("2024 PPR/game", _number(case.get("prior_ppg"), 2)),
                        (
                            "2025 ADP / WR cost",
                            f"{_number(case.get('market_adp'), 1)} / WR{_integer(case.get('market_position_rank'))}",
                        ),
                        (
                            "Projected 2025 PPG / WR rank",
                            f"{_number(case.get('predicted_ppg'), 2)} / WR{_integer(case.get('predicted_position_rank'))}",
                        ),
                        (
                            "Actual 2025 PPG / WR rank",
                            f"{_number(case.get('actual_ppg'), 2)} / WR{_integer(case.get('actual_position_rank'))}",
                        ),
                    ],
                    styles,
                ),
                Spacer(1, 0.12 * inch),
                Paragraph("What the model could see", styles["section"]),
                Paragraph(
                    "Smith-Njigba entered 2025 with "
                    f"{_integer(case.get('prior_targets'))} targets, "
                    f"{_integer(case.get('prior_receiving_yards'))} receiving yards, "
                    f"{_number(case.get('prior_ppg'), 2)} PPR points per game, a prior-team offense rank of "
                    f"{_integer(case.get('team_prior_offense_rank'))}, and a WR schedule-ease rank of "
                    f"{_integer(case.get('sos_ease_rank'))}. High prior production and opportunity were "
                    "positive signals; the model nevertheless projected regression toward his established "
                    f"level and missed the observed result by {_number(case.get('ppg_prediction_error'), 2)} "
                    "PPR points per game.",
                    styles["body"],
                ),
                Spacer(1, 0.08 * inch),
                Paragraph("What changed in the observed season", styles["section"]),
                Paragraph(
                    "His observed target share increased from "
                    f"{_number(100 * float(case.get('prior_target_share', np.nan)), 1, '%')} to "
                    f"{_number(100 * float(case.get('actual_target_share', np.nan)), 1, '%')}, while air-yard "
                    f"share increased from {_number(100 * float(case.get('prior_air_yards_share', np.nan)), 1, '%')} "
                    f"to {_number(100 * float(case.get('actual_air_yards_share', np.nan)), 1, '%')}. Targets rose "
                    f"from {_integer(case.get('prior_targets'))} to {_integer(case.get('actual_targets'))}, and "
                    f"receiving yards rose from {_integer(case.get('prior_receiving_yards'))} to "
                    f"{_integer(case.get('actual_receiving_yards'))}. Seattle's total passing volume did not "
                    "expand; the opportunity became much more concentrated on him. That offseason role shift "
                    "is associated with the observed jump, but a retrospective comparison does not establish "
                    "that any one change caused it. The shift is not fully represented by prior-season box "
                    "scores, team rank, or schedule strength.",
                    styles["body"],
                ),
                Spacer(1, 0.08 * inch),
                Paragraph("Model lesson", styles["section"]),
                Paragraph(
                    "Advanced efficiency and usage metrics can identify an already-strong foundation, but "
                    "depth-chart exits, vacated targets, coordinator changes, and dated roster information are "
                    "needed to anticipate some elite role jumps. The next model version should add those "
                    "preseason-known features and validate them in walk-forward seasons.",
                    styles["body"],
                ),
            ]
        )

    available_positions = [
        position for position in POSITION_ORDER if data["_position_key"].eq(position).any()
    ]
    for position in available_positions:
        story.extend([PageBreak(), Paragraph(f"{position} Draft Value Board", styles["title"])])
        story.append(
            Paragraph(
                "COST is ADP when available and weighted consensus otherwise; MKT is market position rank; "
                "MOD is projected position rank; BEAT is the uncalibrated outperformance likelihood; EDGE is "
                "the number of draft slots the model moves the player earlier. TEAM and SOS are prior offense "
                "rank and upcoming schedule-ease rank.",
                styles["subtitle"],
            )
        )
        position_frame = data[
            data["_position_key"].eq(position)
            & data["aggregate_rank"].notna()
            & data["predicted_ppg"].notna()
        ]
        for category, category_frame in position_frame.groupby(
            "value_category", sort=False, dropna=False
        ):
            category_name = str(category) if pd.notna(category) else "Unclassified"
            category_color = _category_color(category_name)
            rows = [
                [
                    Paragraph(escape(f"{position} | {category_name}"), styles["tier"]),
                    "",
                    "",
                    "",
                    "",
                    "",
                    Paragraph(
                        f"{len(category_frame)} players | {category_actions.get(category_name, 'Review market cost and current context.')}",
                        ParagraphStyle(
                            f"ValueCount{position}{category_name}",
                            parent=styles["small"],
                            textColor=WHITE,
                        ),
                    ),
                    "",
                    "",
                    "",
                    "",
                    "",
                ],
                [
                    "RND",
                    "COST",
                    "PLAYER",
                    "MKT",
                    "MOD",
                    "PPG",
                    "80% RANGE",
                    "BEAT",
                    "EDGE",
                    "TEAM",
                    "SOS",
                    "DRAFT NOTE",
                ],
            ]
            for _, row in category_frame.iterrows():
                rows.append(
                    [
                        _integer(row.get("market_round")),
                        _number(row.get("expected_draft_slot"), 1),
                        _paragraph(row.get("player"), styles["small"]),
                        _integer(row.get("expected_position_rank")),
                        _integer(row.get("predicted_position_rank")),
                        _number(row.get("predicted_ppg"), 1),
                        (
                            f"{_number(row.get('prediction_interval_low_80'), 1)}-"
                            f"{_number(row.get('prediction_interval_high_80'), 1)}"
                        ),
                        _number(
                            100 * float(row.get("probability_beat_expected_rank")),
                            0,
                            "%",
                        )
                        if pd.notna(row.get("probability_beat_expected_rank"))
                        else "-",
                        _number(row.get("draft_slot_value"), 0),
                        _integer(row.get("team_prior_offense_rank")),
                        _integer(row.get("sos_ease_rank")),
                        _paragraph(row.get("recommendation"), styles["small"]),
                    ]
                )
            table = Table(
                rows,
                colWidths=[
                    0.34 * inch,
                    0.45 * inch,
                    1.6 * inch,
                    0.38 * inch,
                    0.38 * inch,
                    0.42 * inch,
                    0.72 * inch,
                    0.48 * inch,
                    0.45 * inch,
                    0.4 * inch,
                    0.38 * inch,
                    4.0 * inch,
                ],
                repeatRows=2,
                hAlign="LEFT",
            )
            table.setStyle(
                TableStyle(
                    [
                        ("SPAN", (0, 0), (5, 0)),
                        ("SPAN", (6, 0), (11, 0)),
                        ("BACKGROUND", (0, 0), (-1, 0), category_color),
                        ("BACKGROUND", (0, 1), (-1, 1), NAVY),
                        ("TEXTCOLOR", (0, 0), (-1, 1), WHITE),
                        ("FONTNAME", (0, 1), (-1, 1), "Helvetica-Bold"),
                        ("FONTSIZE", (0, 1), (-1, 1), 6.5),
                        ("FONTSIZE", (0, 2), (-1, -1), 6.8),
                        ("ALIGN", (0, 1), (1, -1), "CENTER"),
                        ("ALIGN", (3, 1), (10, -1), "CENTER"),
                        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                        ("GRID", (0, 1), (-1, -1), 0.35, LINE),
                        ("ROWBACKGROUNDS", (0, 2), (-1, -1), [WHITE, PALE]),
                        ("TOPPADDING", (0, 0), (-1, 0), 5),
                        ("BOTTOMPADDING", (0, 0), (-1, 0), 5),
                        ("TOPPADDING", (0, 1), (-1, -1), 3),
                        ("BOTTOMPADDING", (0, 1), (-1, -1), 3),
                        ("LEFTPADDING", (0, 0), (-1, -1), 2.5),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 2.5),
                    ]
                )
            )
            story.extend([table, Spacer(1, 0.12 * inch)])

    decorator = _page_decorator("All-Round Value")
    doc.build(story, onFirstPage=decorator, onLaterPages=decorator)
    return buffer.getvalue()


__all__ = [
    "build_risk_assessment_pdf",
    "build_tiered_rankings_pdf",
    "build_value_assessment_pdf",
]
