"""
Automatic business-insight generation from a scored ticket dataset.
Pure pandas aggregation -> plain-English bullet insights, no LLM call
required (keeps the app fast, offline-capable, and deterministic).
"""

import pandas as pd


def generate_insights(df: pd.DataFrame) -> dict:
    # Defensive guard: if a caller accidentally passes a frame with duplicate
    # column names (e.g. both a ground-truth and predicted column sharing a
    # label), keep only the first occurrence so downstream selection always
    # yields a 1-D Series rather than raising a pandas grouping error.
    if df.columns.duplicated().any():
        df = df.loc[:, ~df.columns.duplicated()]

    insights = {"headline": [], "recommendations": []}

    if "Category" in df.columns and len(df):
        top_cat = df["Category"].value_counts().idxmax()
        top_cat_pct = df["Category"].value_counts(normalize=True).max() * 100
        insights["headline"].append(
            f"'{top_cat}' is the most common issue, accounting for {top_cat_pct:.1f}% of all tickets."
        )

    if "Department" in df.columns and len(df):
        top_dept = df["Department"].value_counts().idxmax()
        dept_count = df["Department"].value_counts().max()
        insights["headline"].append(
            f"'{top_dept}' receives the highest ticket volume ({dept_count} tickets)."
        )

    if "Priority" in df.columns and len(df):
        pdist = df["Priority"].value_counts(normalize=True) * 100
        high_pct = pdist.get("High", 0)
        insights["headline"].append(
            f"{high_pct:.1f}% of tickets are classified as High priority."
        )
        if high_pct > 30:
            insights["recommendations"].append(
                "High-priority volume is elevated (>30%) — consider adding on-call escalation capacity."
            )

    if "Product" in df.columns and len(df):
        top_prod = df["Product"].value_counts().idxmax()
        insights["headline"].append(f"'{top_prod}' is the most affected product line.")

    if "Created Date" in df.columns and len(df):
        try:
            hours = pd.to_datetime(df["Created Date"]).dt.hour
            peak_hour = hours.value_counts().idxmax()
            insights["headline"].append(f"Peak support volume occurs around {peak_hour}:00.")
        except Exception:
            pass

    if "Resolution Time" in df.columns and len(df):
        avg_res = pd.to_numeric(df["Resolution Time"], errors="coerce").mean()
        if pd.notna(avg_res):
            insights["headline"].append(f"Average resolution time is {avg_res:.1f} hours.")
            if avg_res > 24:
                insights["recommendations"].append(
                    "Average resolution time exceeds 24 hours — review staffing for high-volume categories."
                )

    if "Category" in df.columns and "Priority" in df.columns and len(df):
        crit = df[df["Priority"] == "High"]["Category"].value_counts()
        if len(crit):
            insights["recommendations"].append(
                f"Focus root-cause analysis on '{crit.idxmax()}', the top driver of High-priority tickets."
            )

    if not insights["recommendations"]:
        insights["recommendations"].append(
            "Ticket volume and priority distribution appear healthy; maintain current staffing levels."
        )

    insights["executive_summary"] = (
        f"Across {len(df)} tickets analyzed, "
        + " ".join(insights["headline"])
    )
    return insights
