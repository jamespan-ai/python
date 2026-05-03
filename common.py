"""Shared utilities for standalone lesson scripts."""

from __future__ import annotations

import importlib
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"

_REQUIRED = [
    ("numpy", "numpy"),
    ("pandas", "pandas"),
    ("scipy", "scipy"),
    ("sklearn", "scikit-learn"),
]


def ensure_packages() -> None:
    missing: list[str] = []
    for module_name, package_name in _REQUIRED:
        try:
            importlib.import_module(module_name)
        except ModuleNotFoundError:
            missing.append(package_name)
    if missing:
        names = ", ".join(sorted(set(missing)))
        raise SystemExit(f"Missing required packages: {names}\\nInstall with: uv sync")


def load_data() -> dict[str, Any]:
    import pandas as pd

    return {
        "customers": pd.read_csv(RAW / "customers.csv"),
        "products": pd.read_csv(RAW / "products.csv"),
        "orders": pd.read_csv(RAW / "orders.csv"),
        "order_items": pd.read_csv(RAW / "order_items.csv"),
        "sessions": pd.read_csv(RAW / "sessions.csv"),
        "events": pd.read_csv(RAW / "events.csv"),
        "ab_assignments": pd.read_csv(RAW / "ab_assignments.csv"),
    }


def order_facts(data: dict[str, Any]):
    import pandas as pd

    items = data["order_items"].copy()
    items["line_revenue"] = items["quantity"] * items["unit_price"] * (1 - items["discount_rate"])
    facts = (
        items.groupby("order_id", as_index=False)["line_revenue"]
        .sum()
        .merge(data["orders"], on="order_id", how="left")
        .query("status == 'completed'")
    )
    facts["order_date"] = pd.to_datetime(facts["order_date"])
    return facts


def build_features(data: dict[str, Any]):
    import pandas as pd

    events = data["events"]
    sessions = data["sessions"].copy()

    event_counts = (
        events.groupby(["session_id", "event_type"]).size().unstack(fill_value=0).reset_index()
        if not events.empty
        else pd.DataFrame({"session_id": sessions["session_id"]})
    )
    for col in ["page_view", "add_to_cart", "purchase"]:
        if col not in event_counts.columns:
            event_counts[col] = 0

    sessions = sessions.merge(event_counts[["session_id", "page_view", "add_to_cart", "purchase"]], on="session_id", how="left")
    sessions[["page_view", "add_to_cart", "purchase"]] = sessions[["page_view", "add_to_cart", "purchase"]].fillna(0).astype(int)
    sessions = sessions.merge(data["customers"][["customer_id", "segment", "acquisition_channel"]], on="customer_id", how="left")

    dt = pd.to_datetime(sessions["session_start"])
    sessions["session_hour"] = dt.dt.hour
    sessions["is_weekend"] = (dt.dt.dayofweek >= 5).astype(int)
    sessions["target"] = (sessions["purchase"] > 0).astype(int)
    return sessions


def configure_plot_fonts() -> bool:
    """Configure a CJK-capable plotting font when available.

    Returns True when a CJK font is found, otherwise False.
    """
    from matplotlib import font_manager
    from matplotlib import rcParams

    cjk_candidates = [
        "Microsoft JhengHei",
        "PingFang TC",
        "Noto Sans CJK TC",
        "Noto Sans CJK SC",
        "Source Han Sans TW",
        "Source Han Sans CN",
        "SimHei",
        "Arial Unicode MS",
    ]
    available_fonts = {f.name for f in font_manager.fontManager.ttflist}
    chosen_font = next((name for name in cjk_candidates if name in available_fonts), None)
    if chosen_font:
        rcParams["font.sans-serif"] = [chosen_font, "DejaVu Sans"]
        rcParams["axes.unicode_minus"] = False
        print(f"Using CJK font: {chosen_font}")
        return True

    print(
        "No CJK font found. Falling back to English labels. "
        "To render Chinese text, install a font such as 'Microsoft JhengHei' "
        "or 'Noto Sans CJK TC'."
    )
    return False
