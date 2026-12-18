import argparse
from rca.data import discover_cases

def main():
    p = argparse.ArgumentParser()
    p.add_argument("dataset_root")
    args = p.parse_args()
    cases = discover_cases(args.dataset_root)
    print(f"Discovered {len(cases)} cases")
    for case in cases[:5]:
        print(f"{case.service=} {case.fault=} {case.case_id=} "
              f"metrics={case.metrics_path.name} logs={bool(case.logs_path)} "
              f"traces={bool(case.traces_path)} inject={case.inject_time}")
        df = case.metrics()
        print(" metrics shape:", df.shape, "time range:", df.time.min(), df.time.max())
        if case.logs_path:
            print(" logs columns:", case.logs().columns.tolist())
        if case.traces_path:
            print(" traces columns:", case.traces().columns.tolist())

if __name__ == "__main__":
    main()
