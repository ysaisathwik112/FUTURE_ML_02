"""
Dataset validation helpers and a synthetic sample-ticket generator so the
app is fully explorable without requiring the user to bring their own CSV.
"""

import random

import numpy as np
import pandas as pd

REQUIRED_COLUMNS = ["Ticket Description"]
RECOMMENDED_COLUMNS = [
    "Ticket ID", "Customer ID", "Ticket Title", "Ticket Description",
    "Created Date", "Department", "Product", "Customer Type",
    "Previous Priority", "Resolution Time", "Status", "Assigned Team",
    "Category", "Priority",
]

CATEGORIES = [
    "Technical Issue", "Billing", "Payment", "Refund", "Account Access",
    "Password Reset", "Subscription", "Bug Report", "Feature Request",
    "General Inquiry", "Complaint", "Shipping", "Delivery",
    "Product Information", "Other",
]

TEMPLATES = {
    "Technical Issue": [
        "The application keeps crashing whenever I try to open the dashboard.",
        "I'm getting a 500 error every time I try to save my project.",
        "The mobile app freezes on the loading screen after the last update.",
        "Our integration stopped syncing data since this morning, production down.",
    ],
    "Billing": [
        "I was billed twice for my subscription this month, please fix this.",
        "My invoice shows an incorrect amount compared to my plan.",
        "Can you explain the extra charge on my latest billing statement?",
    ],
    "Payment": [
        "My payment failed even though my card has sufficient funds.",
        "The payment gateway is not accepting my credit card, this is urgent.",
        "I was overcharged during checkout, I need this resolved immediately.",
    ],
    "Refund": [
        "I would like to request a refund for my last order, it was damaged.",
        "Please process my refund, it has been two weeks with no update.",
        "The product I received did not match the description, refund needed.",
    ],
    "Account Access": [
        "I cannot log into my account, it says my credentials are invalid.",
        "My account got locked out after several failed login attempts.",
        "I am unable to access my dashboard, it just spins forever.",
    ],
    "Password Reset": [
        "I forgot my password and the reset email never arrived.",
        "The password reset link is expired, can you send a new one?",
        "Please help me reset my password, I tried three times already.",
    ],
    "Subscription": [
        "I want to upgrade my subscription plan to the enterprise tier.",
        "How do I cancel my subscription before the next renewal date?",
        "My subscription downgraded automatically without my consent.",
    ],
    "Bug Report": [
        "There is a bug where the export button does nothing when clicked.",
        "Found a glitch in the search filter, results don't match the query.",
        "The chart on the analytics page renders with wrong values.",
    ],
    "Feature Request": [
        "It would be great if you could add dark mode to the app.",
        "Can you add support for exporting reports to Excel format?",
        "Please consider adding two-factor authentication as a feature.",
    ],
    "General Inquiry": [
        "What are your current business hours for customer support?",
        "Do you offer discounts for annual subscription plans?",
        "I just wanted to ask how the loyalty program works.",
    ],
    "Complaint": [
        "I am extremely unhappy with the service I received, unacceptable.",
        "This is the third time I'm contacting support about the same issue.",
        "Your customer service has been terrible, I am furious right now.",
    ],
    "Shipping": [
        "My order has not shipped yet and it has been five business days.",
        "The shipping address on my order is incorrect, please update it.",
        "Tracking information for my shipment hasn't updated in days.",
    ],
    "Delivery": [
        "My package was marked delivered but I never received it.",
        "The delivery was delayed by over a week without any notice.",
        "Delivery driver left the package at the wrong address.",
    ],
    "Product Information": [
        "Can you tell me more about the specifications of this product?",
        "Does this product come with a warranty and how long is it?",
        "I want to know if this item is compatible with older devices.",
    ],
    "Other": [
        "Just wanted to say thank you for the great support last week.",
        "I have a general question that doesn't fit other categories.",
        "Following up on a previous conversation with your team.",
    ],
}

DEPARTMENTS = ["Technical Support", "Billing", "Customer Success", "Logistics", "Sales"]
PRODUCTS = ["CloudSync Pro", "DataVault", "PayEasy", "TeamBoard", "MobileConnect"]
CUSTOMER_TYPES = ["Standard", "Premium", "Enterprise", "VIP"]
STATUSES = ["Open", "In Progress", "Resolved", "Closed"]
TEAMS = ["Tier 1", "Tier 2", "Escalations", "Engineering"]

CATEGORY_TO_PRIORITY_BIAS = {
    "Technical Issue": [0.5, 0.35, 0.15], "Payment": [0.6, 0.3, 0.1],
    "Billing": [0.4, 0.4, 0.2], "Refund": [0.35, 0.4, 0.25],
    "Account Access": [0.45, 0.35, 0.2], "Password Reset": [0.1, 0.3, 0.6],
    "Subscription": [0.15, 0.35, 0.5], "Bug Report": [0.35, 0.4, 0.25],
    "Feature Request": [0.05, 0.25, 0.7], "General Inquiry": [0.02, 0.18, 0.8],
    "Complaint": [0.55, 0.3, 0.15], "Shipping": [0.2, 0.45, 0.35],
    "Delivery": [0.25, 0.45, 0.3], "Product Information": [0.02, 0.18, 0.8],
    "Other": [0.1, 0.3, 0.6],
}


def generate_sample_dataset(n_rows: int = 600, seed: int = 42) -> pd.DataFrame:
    rng = random.Random(seed)
    np.random.seed(seed)
    rows = []
    start_date = pd.Timestamp("2025-01-01")

    for i in range(n_rows):
        category = rng.choice(CATEGORIES)
        desc = rng.choice(TEMPLATES[category])
        priority = rng.choices(["High", "Medium", "Low"],
                                weights=CATEGORY_TO_PRIORITY_BIAS[category])[0]
        created = start_date + pd.Timedelta(days=int(rng.random() * 180),
                                             hours=int(rng.random() * 24))
        rows.append({
            "Ticket ID": f"TCK-{10000 + i}",
            "Customer ID": f"CUST-{rng.randint(1000, 9999)}",
            "Ticket Title": desc.split(".")[0][:60],
            "Ticket Description": desc,
            "Created Date": created,
            "Department": rng.choice(DEPARTMENTS),
            "Product": rng.choice(PRODUCTS),
            "Customer Type": rng.choice(CUSTOMER_TYPES),
            "Previous Priority": rng.choice(["High", "Medium", "Low"]),
            "Resolution Time": round(rng.uniform(0.5, 72), 1),
            "Status": rng.choice(STATUSES),
            "Assigned Team": rng.choice(TEAMS),
            "Category": category,
            "Priority": priority,
        })
    return pd.DataFrame(rows)


def validate_dataset(df: pd.DataFrame) -> dict:
    report = {}
    report["n_rows"] = len(df)
    report["n_cols"] = df.shape[1]
    report["columns"] = list(df.columns)
    report["missing_required"] = [c for c in REQUIRED_COLUMNS if c not in df.columns]
    report["missing_recommended"] = [c for c in RECOMMENDED_COLUMNS if c not in df.columns]
    report["null_counts"] = df.isnull().sum().to_dict()
    report["duplicate_rows"] = int(df.duplicated().sum())
    report["dtypes"] = df.dtypes.astype(str).to_dict()

    invalid = 0
    if "Ticket Description" in df.columns:
        invalid = int(df["Ticket Description"].isnull().sum() +
                      (df["Ticket Description"].astype(str).str.strip() == "").sum())
    report["invalid_records"] = invalid

    if "Category" in df.columns:
        report["category_distribution"] = df["Category"].value_counts().to_dict()
    if "Priority" in df.columns:
        report["priority_distribution"] = df["Priority"].value_counts().to_dict()

    if "Ticket Description" in df.columns:
        lengths = df["Ticket Description"].astype(str).str.len()
        report["ticket_length_stats"] = {
            "mean": float(lengths.mean()), "min": int(lengths.min()),
            "max": int(lengths.max()), "median": float(lengths.median()),
        }

    report["is_valid"] = len(report["missing_required"]) == 0 and report["n_rows"] > 0
    return report
