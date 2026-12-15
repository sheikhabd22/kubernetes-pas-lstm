"""
Prometheus Metrics Exporter for CostAware-PAS.

Queries Prometheus HTTP API (/api/v1/query_range) to extract:
1. CPU utilization (c_t)
2. Memory usage (m_t)
3. Network I/O (n_t)
4. Request queue depth / in-flight requests (q_t)

Aligned strictly to Delta = 15 s intervals as specified in Section III.B.
Outputs a clean CSV dataset for LSTM training and evaluation.
"""

import argparse
from pathlib import Path
import time
import requests
import pandas as pd

from telemetry.queries import build_prometheus_queries


def query_prometheus_range(
    prometheus_url: str,
    query: str,
    start_time: int,
    end_time: int,
    step_seconds: int = 15,
) -> pd.Series:
    """Queries Prometheus query_range endpoint and returns timestamp-indexed Series."""
    endpoint = f"{prometheus_url.rstrip('/')}/api/v1/query_range"
    params = {
        "query": query,
        "start": start_time,
        "end": end_time,
        "step": f"{step_seconds}s",
    }
    resp = requests.get(endpoint, params=params, timeout=30)
    resp.raise_for_status()
    payload = resp.json()

    if payload["status"] != "success":
        raise RuntimeError(f"Prometheus query failed: {payload}")

    data_results = payload["data"]["result"]
    if not data_results:
        print(f"Warning: query returned no data: {query}")
        return pd.Series(dtype=float)

    values_dict = {}
    for res in data_results:
        for timestamp, val_str in res["values"]:
            ts_int = int(float(timestamp))
            val = float(val_str)
            if not pd.isna(val):
                values_dict[ts_int] = values_dict.get(ts_int, 0.0) + val

    series = pd.Series(values_dict).sort_index()
    series.index = pd.to_datetime(series.index, unit="s")
    return series


def collect_dataset(
    prometheus_url: str = "http://localhost:9090",
    lookback_minutes: int = 60,
    step_seconds: int = 15,
    output_csv: str = "data/real_cluster_telemetry.csv",
    pod_regex: str = "target-service.*",
):
    end_time = int(time.time())
    start_time = end_time - (lookback_minutes * 60)

    print(f"Collecting Prometheus metrics from {prometheus_url}...")
    print(f"Time Window: {lookback_minutes} minutes ({start_time} to {end_time}) with step {step_seconds}s")

    queries = build_prometheus_queries(pod_regex=pod_regex)
    metric_keys = ["cpu", "mem", "net", "queue"]

    series_map = {}
    for metric_name in metric_keys:
        query_str = queries[metric_name]
        print(f"  Querying {metric_name}...")
        try:
            s = query_prometheus_range(prometheus_url, query_str, start_time, end_time, step_seconds)
            series_map[metric_name] = s
        except Exception as e:
            print(f"  Error querying {metric_name}: {e}")
            series_map[metric_name] = pd.Series(dtype=float)

    df = pd.DataFrame(series_map)
    if df.empty:
        raise RuntimeError(
            "No telemetry data returned from Prometheus. Ensure target-service is running, "
            "Locust is generating traffic, and Prometheus port-forward is active."
        )

    # Ensure all 4 columns exist even if one returned empty
    for col in metric_keys:
        if col not in df.columns:
            df[col] = 0.0
    df = df[metric_keys]

    # Forward fill and linear interpolation for short missing gaps (Section III.B)
    df = df.ffill().bfill()
    if len(df) > 1:
        df = df.interpolate(method="time")
    df = df.fillna(0.0)

    # Clip extreme outliers
    for col in df.columns:
        high = df[col].quantile(0.995)
        if pd.notna(high) and high > 0:
            df[col] = df[col].clip(lower=0.0, upper=high)

    out_path = Path(output_csv)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_path, index_label="timestamp")
    print(f"Successfully collected {len(df)} samples! Saved to {out_path}")
    print(df.describe())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Collect Prometheus telemetry for CostAware-PAS")
    parser.add_argument("--url", default="http://localhost:9090", help="Prometheus base URL")
    parser.add_argument("--duration", type=int, default=45, help="Collection duration in minutes")
    parser.add_argument("--step", type=int, default=15, help="Step interval in seconds (default 15)")
    parser.add_argument("--output", default="data/real_cluster_telemetry.csv", help="Output CSV path")
    parser.add_argument("--pod-regex", default="target-service.*", help="Pod label regex")
    args = parser.parse_args()

    collect_dataset(args.url, args.duration, args.step, args.output, args.pod_regex)
