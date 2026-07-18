"""
Business-rule-driven priority engine.

Combines: predicted category, sentiment, urgency keywords, customer type,
and model confidence into a final High / Medium / Low priority with a
human-readable explanation. This mirrors how real support platforms layer
deterministic business rules on top of ML predictions rather than trusting
the model output as the sole priority signal.
"""

from .preprocessing import count_urgency_keywords

HIGH_RISK_CATEGORIES = {"Technical Issue", "Payment", "Billing", "Account Access",
                         "Bug Report", "Refund", "Complaint"}
MEDIUM_RISK_CATEGORIES = {"Password Reset", "Subscription", "Shipping", "Delivery"}

VIP_CUSTOMER_TYPES = {"enterprise", "vip", "premium", "priority"}


def predict_priority(category: str, sentiment_label: str, raw_text: str,
                      customer_type: str = "", confidence: float = 1.0) -> dict:
    score = 0
    reasons = []

    urgency_hits = count_urgency_keywords(raw_text or "")
    if urgency_hits:
        score += 3
        reasons.append(f"mentions urgent language ({', '.join(urgency_hits[:2])})")

    if category in HIGH_RISK_CATEGORIES:
        score += 2
        reasons.append(f"category '{category}' is business-critical")
    elif category in MEDIUM_RISK_CATEGORIES:
        score += 1
        reasons.append(f"category '{category}' typically needs timely handling")

    if sentiment_label == "Negative":
        score += 2
        reasons.append("customer sentiment is negative")
    elif sentiment_label == "Positive":
        score -= 1

    ctype = (customer_type or "").strip().lower()
    if ctype in VIP_CUSTOMER_TYPES:
        score += 2
        reasons.append(f"customer type '{customer_type}' is high-value")

    if confidence < 0.5:
        score -= 1
        reasons.append("model confidence is low, so priority is softened")

    if score >= 5:
        level = "High"
        emoji = "🔴"
    elif score >= 2:
        level = "Medium"
        emoji = "🟠"
    else:
        level = "Low"
        emoji = "🟢"

    if reasons:
        explanation = f"{level} Priority because the ticket " + "; ".join(reasons) + "."
    else:
        explanation = f"{level} Priority — no strong urgency, risk, or sentiment signals detected."

    return {"priority": level, "emoji": emoji, "score": score, "explanation": explanation,
            "signals": reasons}
