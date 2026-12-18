import pandas as pd
from pathlib import Path
from rca.data import discover_cases
from rca.features import extract_features, service_from_metric

def test_service_parser():
    assert service_from_metric("checkoutservice_container-cpu-usage-seconds-total") == "checkoutservice"
    assert service_from_metric("ts-auth-service_cpu") == "ts-auth-service"

def test_feature_extraction_detects_shift():
    df = pd.DataFrame({
        "time": list(range(100)),
        "checkoutservice_cpu": [1.0] * 60 + [10.0] * 40,
        "frontend_cpu": [2.0] * 100
    })
    result = extract_features(df, 60, baseline_seconds=50,
                              incident_seconds=30, min_baseline_points=10)
    assert result["features"]
    assert result["features"][0]["service"] == "checkoutservice"

def test_discover_metrics_csv(tmp_path):
    case = tmp_path / "RE2-OB" / "checkoutservice_cpu" / "1"
    case.mkdir(parents=True)
    (case / "metrics.csv").write_text("time,checkoutservice_container-cpu\n1,2\n2,3\n3,4\n")
    (case / "inject_time.txt").write_text("2")
    found = discover_cases(tmp_path)
    assert len(found) == 1
    assert found[0].service == "checkoutservice"
    assert found[0].inject_time == 2
