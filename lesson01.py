from common import ensure_packages, load_data


def lesson01(data) -> None:
    print("Lesson 1: project framing")
    print("Business goal: increase completed-order revenue with controlled risk.")
    print("Main KPI: revenue, conversion rate, AOV.")
    for name, df in data.items():
        print(f"{name:14} rows={len(df):6} cols={len(df.columns)}")


def main() -> None:
    ensure_packages()
    data = load_data()
    lesson01(data)


if __name__ == "__main__":
    main()
