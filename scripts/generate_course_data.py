"""Generate a reproducible e-commerce dataset for the 16-lesson course."""

from __future__ import annotations

import csv
import math
import random
import sqlite3
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path


SEED = 20260217
START_DATE = datetime(2024, 1, 1)
END_DATE = datetime(2025, 12, 31)


def random_date(rng: random.Random, start: datetime, end: datetime) -> datetime:
    delta_days = (end - start).days
    return start + timedelta(days=rng.randint(0, delta_days))


def write_csv(path: Path, rows: list[dict], headers: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=headers)
        writer.writeheader()
        writer.writerows(rows)


def generate_customers(rng: random.Random, n: int = 2500) -> list[dict]:
    channels = ["organic", "ads", "referral", "partner", "social"]
    cities = ["Taipei", "Taichung", "Kaohsiung", "Tainan", "Hsinchu", "Taoyuan"]
    segments = ["new", "growth", "vip"]
    rows = []
    for cid in range(1, n + 1):
        signup = random_date(rng, START_DATE - timedelta(days=400), END_DATE - timedelta(days=30))
        segment = rng.choices(segments, weights=[0.6, 0.3, 0.1])[0]
        rows.append(
            {
                "customer_id": cid,
                "signup_date": signup.date().isoformat(),
                "acquisition_channel": rng.choice(channels),
                "city": rng.choice(cities),
                "segment": segment,
            }
        )
    return rows


def generate_products(rng: random.Random) -> list[dict]:
    categories = ["electronics", "home", "beauty", "grocery", "sports", "fashion"]
    rows = []
    pid = 1
    for category in categories:
        for _ in range(10):
            # TWD is represented as integer dollars for this course dataset.
            price = rng.randint(100, 5000)
            rows.append(
                {
                    "product_id": pid,
                    "category": category,
                    "unit_price": price,
                }
            )
            pid += 1
    return rows


def generate_orders_and_items(
    rng: random.Random, customers: list[dict], products: list[dict], n_orders: int = 22000
) -> tuple[list[dict], list[dict]]:
    payment_types = ["card", "atm", "cod", "wallet"]
    statuses = ["completed", "cancelled", "refunded"]
    product_prices = {int(p["product_id"]): int(p["unit_price"]) for p in products}
    customer_ids = [int(c["customer_id"]) for c in customers]

    orders: list[dict] = []
    items: list[dict] = []
    for oid in range(1, n_orders + 1):
        order_dt = random_date(rng, START_DATE, END_DATE)
        status = rng.choices(statuses, weights=[0.93, 0.04, 0.03])[0]
        customer_id = rng.choice(customer_ids)
        payment_type = rng.choices(payment_types, weights=[0.5, 0.25, 0.1, 0.15])[0]

        orders.append(
            {
                "order_id": oid,
                "customer_id": customer_id,
                "order_date": order_dt.date().isoformat(),
                "status": status,
                "payment_type": payment_type,
            }
        )

        n_items = rng.choices([1, 2, 3, 4], weights=[0.45, 0.35, 0.15, 0.05])[0]
        for _ in range(n_items):
            product_id = rng.randint(1, len(products))
            qty = rng.choices([1, 2, 3], weights=[0.8, 0.17, 0.03])[0]
            list_price = product_prices[product_id]
            discount_rate = rng.choices([0, 0.05, 0.1, 0.15, 0.2], weights=[0.4, 0.25, 0.2, 0.1, 0.05])[0]
            items.append(
                {
                    "order_id": oid,
                    "product_id": product_id,
                    "quantity": qty,
                    "unit_price": int(list_price),
                    "discount_rate": discount_rate,
                }
            )
    return orders, items


def generate_sessions_and_events(
    rng: random.Random, customers: list[dict], orders: list[dict], items: list[dict], n_sessions: int = 70000
) -> tuple[list[dict], list[dict], list[dict]]:
    devices = ["mobile", "desktop", "tablet"]
    traffic = ["seo", "sem", "direct", "social", "email"]
    campaigns = ["none", "spring_sale", "double11", "new_user", "retarget"]

    customer_ids = [int(c["customer_id"]) for c in customers]
    customer_map = {int(c["customer_id"]): c for c in customers}
    order_map = {int(o["order_id"]): o for o in orders if o["status"] == "completed"}
    item_rev: dict[int, float] = defaultdict(float)
    for row in items:
        oid = int(row["order_id"])
        amount = int(row["quantity"]) * float(row["unit_price"]) * (1 - float(row["discount_rate"]))
        item_rev[oid] += amount

    assignments = []
    assign_map = {}
    for cid in customer_ids:
        group = rng.choices(["A", "B"], weights=[0.5, 0.5])[0]
        assign_date = random_date(rng, START_DATE, START_DATE + timedelta(days=15))
        assignments.append(
            {
                "customer_id": cid,
                "experiment_group": group,
                "assign_date": assign_date.date().isoformat(),
            }
        )
        assign_map[cid] = group

    sessions = []
    events = []
    order_ids = list(order_map.keys())
    orders_by_customer: dict[int, list[int]] = defaultdict(list)
    for oid, o in order_map.items():
        orders_by_customer[int(o["customer_id"])].append(oid)

    def sigmoid(x: float) -> float:
        return 1.0 / (1.0 + math.exp(-x))

    device_w = {"mobile": -0.25, "desktop": 0.2, "tablet": -0.6}
    traffic_w = {"seo": 0.15, "sem": -0.05, "direct": 0.0, "social": -0.1, "email": 0.35}
    campaign_w = {"none": -0.15, "spring_sale": 0.12, "double11": 0.24, "new_user": 0.08, "retarget": 0.5}
    segment_w = {"new": -0.3, "growth": 0.08, "vip": 0.45}
    hour_w = [(-0.2 if h <= 6 else 0.12 if 19 <= h <= 23 else 0.0) for h in range(24)]

    for sid in range(1, n_sessions + 1):
        cid = rng.choice(customer_ids)
        start = random_date(rng, START_DATE, END_DATE) + timedelta(hours=rng.randint(0, 23), minutes=rng.randint(0, 59))
        device = rng.choices(devices, weights=[0.62, 0.33, 0.05])[0]
        source = rng.choice(traffic)
        campaign = rng.choices(campaigns, weights=[0.55, 0.12, 0.08, 0.15, 0.1])[0]
        group = assign_map[cid]
        sessions.append(
            {
                "session_id": sid,
                "customer_id": cid,
                "session_start": start.isoformat(timespec="minutes"),
                "device": device,
                "traffic_source": source,
                "campaign": campaign,
                "experiment_group": group,
            }
        )

        n_views = rng.randint(1, 5)
        for i in range(n_views):
            t = start + timedelta(minutes=i * rng.randint(1, 5))
            events.append(
                {
                    "event_id": len(events) + 1,
                    "session_id": sid,
                    "event_type": "page_view",
                    "event_time": t.isoformat(timespec="minutes"),
                    "order_id": "",
                    "revenue": 0.0,
                }
            )

        add_to_cart_prob = 0.16
        add_to_cart_prob += 0.1 if campaign in {"retarget", "double11"} else 0.0
        add_to_cart_prob += 0.06 if device == "desktop" else 0.0
        add_to_cart_prob -= 0.04 if source == "social" else 0.0
        add_to_cart_prob = min(max(add_to_cart_prob, 0.05), 0.65)
        has_cart = rng.random() < add_to_cart_prob
        if has_cart:
            t = start + timedelta(minutes=rng.randint(1, 15))
            events.append(
                {
                    "event_id": len(events) + 1,
                    "session_id": sid,
                    "event_type": "add_to_cart",
                    "event_time": t.isoformat(timespec="minutes"),
                    "order_id": "",
                    "revenue": 0.0,
                }
            )

        segment = customer_map[cid]["segment"]
        purchase_logit = -2.2
        purchase_logit += device_w[device]
        purchase_logit += traffic_w[source]
        purchase_logit += campaign_w[campaign]
        purchase_logit += segment_w[segment]
        purchase_logit += hour_w[start.hour]
        purchase_logit += 1.15 if has_cart else 0.0
        purchase_logit += 0.08 if group == "B" else 0.0
        purchase_prob = min(max(sigmoid(purchase_logit), 0.01), 0.9)
        if rng.random() < purchase_prob:
            customer_orders = orders_by_customer.get(cid)
            oid = rng.choice(customer_orders) if customer_orders else rng.choice(order_ids)
            t = start + timedelta(minutes=rng.randint(3, 25))
            events.append(
                {
                    "event_id": len(events) + 1,
                    "session_id": sid,
                    "event_type": "purchase",
                    "event_time": t.isoformat(timespec="minutes"),
                    "order_id": oid,
                    "revenue": round(item_rev.get(oid, 0.0), 2),
                }
            )

    return sessions, events, assignments


def write_sqlite(db_path: Path, tables: dict[str, list[dict]]) -> None:
    def infer_sqlite_type(rows: list[dict], col: str) -> str:
        for row in rows:
            value = row.get(col)
            if value is None or value == "":
                continue
            if isinstance(value, bool):
                return "INTEGER"
            if isinstance(value, int):
                return "INTEGER"
            if isinstance(value, float):
                return "REAL"
            return "TEXT"
        return "TEXT"

    if db_path.exists():
        db_path.unlink()
    conn = sqlite3.connect(db_path)
    try:
        for name, rows in tables.items():
            if not rows:
                continue
            cols = list(rows[0].keys())
            col_defs = ", ".join(f"{c} {infer_sqlite_type(rows, c)}" for c in cols)
            conn.execute(f"CREATE TABLE {name} ({col_defs});")
            placeholders = ", ".join("?" for _ in cols)
            conn.executemany(
                f"INSERT INTO {name} ({', '.join(cols)}) VALUES ({placeholders});",
                [[r[c] for c in cols] for r in rows],
            )
        conn.commit()
    finally:
        conn.close()


def main() -> None:
    rng = random.Random(SEED)
    root = Path(__file__).resolve().parents[1]
    raw_dir = root / "data" / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)

    customers = generate_customers(rng)
    products = generate_products(rng)
    orders, order_items = generate_orders_and_items(rng, customers, products)
    sessions, events, assignments = generate_sessions_and_events(rng, customers, orders, order_items)

    write_csv(raw_dir / "customers.csv", customers, list(customers[0].keys()))
    write_csv(raw_dir / "products.csv", products, list(products[0].keys()))
    write_csv(raw_dir / "orders.csv", orders, list(orders[0].keys()))
    write_csv(raw_dir / "order_items.csv", order_items, list(order_items[0].keys()))
    write_csv(raw_dir / "sessions.csv", sessions, list(sessions[0].keys()))
    write_csv(raw_dir / "events.csv", events, list(events[0].keys()))
    write_csv(raw_dir / "ab_assignments.csv", assignments, list(assignments[0].keys()))

    write_sqlite(
        raw_dir / "course.db",
        {
            "customers": customers,
            "products": products,
            "orders": orders,
            "order_items": order_items,
            "sessions": sessions,
            "events": events,
            "ab_assignments": assignments,
        },
    )
    print("Generated dataset at data/raw/ with CSV files and course.db")


if __name__ == "__main__":
    main()
