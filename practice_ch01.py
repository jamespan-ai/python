from common import ensure_packages, load_data, order_facts


def practice_ch01(data) -> None:
    print(
        "Chapter 1 Practice: KPI formula + verifiable hypotheses + success thresholds"
    )

    orders = data["orders"]
    facts = order_facts(data)
    sessions = data["sessions"]
    events = data["events"]

    completed_orders = orders[orders["status"] == "completed"]
    refunded_orders = orders[orders["status"].isin(["cancelled", "refunded"])]
    purchase_sessions = events.loc[
        events["event_type"] == "purchase", "session_id"
    ].nunique()

    revenue = facts["line_revenue"].sum()
    cvr = purchase_sessions / len(sessions)
    aov = revenue / len(completed_orders)
    refund_rate = len(refunded_orders) / len(orders)

    print("KPI formulas:")
    print(
        "- Revenue = SUM(quantity * unit_price * (1 - discount_rate)) on completed orders"
    )
    print("  tables: order_items + orders")
    print("- CVR = purchase_sessions / total_sessions")
    print("  tables: events + sessions")
    print("- AOV = revenue / completed_orders")
    print("  tables: order_items + orders")
    print("- Refund Rate = cancelled_or_refunded_orders / all_orders")
    print("  table: orders")

    print("\nCurrent dataset baseline:")
    print(f"- Revenue: {revenue:,.2f}")
    print(f"- CVR: {cvr:.4%}")
    print(f"- AOV: {aov:,.2f}")
    print(f"- Refund Rate: {refund_rate:.4%}")

    print("\nThree verifiable hypotheses:")
    print("1) CVR(organic) >= CVR(ads) + 1.0pp")
    print("2) AOV(vip) >= AOV(new) * 1.30")
    print("3) desktop CVR >= mobile CVR + 2.0pp")

    print("\nSuccess thresholds:")
    print("- Main metric: CVR lift >= +1.2pp")
    print("- Guardrail: refund rate <= 3.5%")


def main() -> None:
    ensure_packages()
    data = load_data()
    practice_ch01(data)


if __name__ == "__main__":
    main()
