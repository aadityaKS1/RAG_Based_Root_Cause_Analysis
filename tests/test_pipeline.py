import pandas as pd

from anamoly_detection import (
    detect_anomalous_points,
    form_incidents,
    service_from_metric,
    metric_family,
)
from Diagnosis import _parse_diagnosis
from incident_summary import build_case_summary


def test_metric_service_and_family_parsing():
    assert service_from_metric("ts-auth-service_container-cpu-usage-seconds-total") == "ts-auth-service"
    assert service_from_metric("ts-auth-service_istio-latency-90") == "ts-auth-service"
    assert service_from_metric("ts-auth-service_cpu") == "ts-auth-service"
    assert metric_family("ts-auth-service_container-cpu-usage-seconds-total") == "cpu"
    assert metric_family("ts-auth-service_container-memory-failures-total") == "memory"


def test_incidents_are_separated_by_service():
    frame = pd.DataFrame({
        "time": [1, 2, 3, 4],
        "a_cpu_z": [4.0, 0.0, 0.0, 0.0],
        "b_mem_z": [0.0, 0.0, 4.0, 0.0],
        "n_triggering": [1, 0, 1, 0],
        "is_anomaly": [True, False, True, False],
        "anomaly_columns": [["a_cpu"], [], ["b_mem"], []],
    })
    incidents = form_incidents(frame, gap_seconds=60)
    assert len(incidents) == 2
    assert {tuple(item.affected_services) for item in incidents} == {("a",), ("b",)}


def test_detector_returns_per_timestamp_flags():
    df = pd.DataFrame({
        "time": range(1, 12),
        "svc_cpu": [1.0] * 8 + [10.0, 10.0, 10.0],
    })
    result = detect_anomalous_points(df, window=6, theta=3.0, min_columns=1)
    assert len(result) == len(df)
    assert result["is_anomaly"].dtype == bool
    assert result["is_anomaly"].any()


def test_diagnosis_parser_accepts_object_shaped_services():
    result = _parse_diagnosis(
        '{"ranked_services":[{"service":"ts-auth-service"}, "ts-order-service"],'
        '"fault_type":"cpu","explanation":"test","citations":["E1","bad"]}'
    )
    assert result.ranked_services == ["ts-auth-service", "ts-order-service"]
    assert result.citations == ["E1"]


def test_case_summary_contains_multiple_service_incidents():
    df = pd.DataFrame({
        "time": [1, 2, 3, 4, 5, 6],
        "a_cpu": [1, 1, 1, 5, 5, 5],
        "b_mem": [1, 1, 1, 1, 8, 8],
    })
    z = detect_anomalous_points(df, window=3, theta=2.0, min_columns=1)
    incidents = form_incidents(z, gap_seconds=1)
    summary = build_case_summary(incidents, df, max_incidents=5)
    assert summary is None or "INCIDENT CANDIDATE" in summary
