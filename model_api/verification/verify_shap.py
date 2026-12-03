from pathlib import Path
from urllib.parse import urlsplit
import argparse
import contextlib
import io
import sys
import time

import httpx
import numpy as np


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def load_test_cases():
    p = Path(__file__).resolve().parents[1] / "verify_api.py"
    source = p.read_text(encoding="utf-8")

    marker = "differences = []"
    require(source.count(marker) == 1, "Unexpected verification source")

    source = source.split(marker)[0]

    ns = {
        "__file__": str(p),
        "__name__": "__main__"
    }

    original_argv = sys.argv[:]

    try:
        sys.argv = [str(p)]
        with contextlib.redirect_stdout(io.StringIO()):
            exec(compile(source, str(p), "exec"), ns)
    finally:
        sys.argv = original_argv

    return ns["payloads"], ns["selected"], ns["ref"]


def factor_map(result):
    e = result["explanation"]
    return {
        f["feature"]: f["shap_pp"]
        for f in (
            e["risk_increasing_factors"]
            + e["risk_decreasing_factors"]
        )
    }


def post(client, endpoint, payload):
    r = client.post(endpoint, json=payload)
    require(r.status_code == 200, f"HTTP status: {r.status_code}")
    return r.json()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:8001"
    )
    args = parser.parse_args()

    url = urlsplit(args.base_url)

    require(
        url.scheme == "http"
        and url.hostname in ("127.0.0.1", "::1")
        and url.username is None
        and url.password is None
        and url.path in ("", "/")
        and not url.query
        and not url.fragment,
        "Local API address required"
    )

    payloads, selected, ref = load_test_cases()

    prediction_errors = []
    reference_errors = []
    additivity_errors = []
    repeat_errors = []
    seconds = []
    group_mismatches = 0

    with httpx.Client(
        base_url=args.base_url,
        timeout=180.0,
        trust_env=False,
        follow_redirects=False
    ) as client:

        for i, idx in enumerate(selected, 1):
            payload = payloads[idx]

            pred = post(client, "/predict", payload)

            start = time.perf_counter()

            result = post(
                client,
                "/predict-with-explanation",
                payload
            )

            seconds.append(time.perf_counter() - start)

            e = result["explanation"]
            probability = result["risk_probability"]

            prediction_errors.append(abs(
                probability - pred["risk_probability"]
            ))

            reference_errors.append(abs(
                probability - ref.iloc[idx].calibrated_probability
            ))

            expected = (
                "집중관리군"
                if ref.iloc[idx].selected_fixed_threshold
                else "표준관리군"
            )

            group_mismatches += int(
                result["management_group"] != expected
            )

            increases = e["risk_increasing_factors"]
            decreases = e["risk_decreasing_factors"]

            require(len(increases) <= 5, "Increase count")
            require(len(decreases) <= 5, "Decrease count")

            require(
                e["method"] == "Permutation SHAP",
                "Invalid method"
            )
            require(
                e["probability_type"] == "platt_calibrated",
                "Invalid probability type"
            )
            require(
                e["unit"] == "percentage_point",
                "Invalid unit"
            )

            require(all(
                f["shap_pp"] > 0
                and f["direction"] == "increase"
                for f in increases
            ), "Invalid positive contribution")

            require(all(
                f["shap_pp"] < 0
                and f["direction"] == "decrease"
                for f in decreases
            ), "Invalid negative contribution")

            reconstructed = (
                e["base_probability"]
                + (
                    sum(f["shap_pp"] for f in increases + decreases)
                    + e["other_contribution_pp"]
                ) / 100
            )

            error = max(
                abs(reconstructed - probability),
                abs(e["reconstructed_probability"] - probability),
                abs(e["additivity_error"])
            )

            require(np.isfinite(error), "Non-finite error")
            additivity_errors.append(error)

            if i in (1, 10):
                repeat = post(
                    client,
                    "/predict-with-explanation",
                    payload
                )

                a = factor_map(result)
                b = factor_map(repeat)

                require(a.keys() == b.keys(), "Factor mismatch")

                repeat_errors.append(max(
                    [abs(a[k] - b[k]) for k in a] + [
                        abs(
                            e["base_probability"]
                            - repeat["explanation"]["base_probability"]
                        ) * 100,
                        abs(
                            e["other_contribution_pp"]
                            - repeat["explanation"]["other_contribution_pp"]
                        )
                    ]
                ))

            print(f"Case {i:02d}: checked")

    print("\n[HTTP SHAP verification]")
    print("Cases:", len(additivity_errors))
    print("Prediction max difference:", max(prediction_errors))
    print("Reference max difference:", max(reference_errors))
    print("Max additivity error:", max(additivity_errors))
    print("Group mismatches:", group_mismatches)
    print("Mean seconds:", np.mean(seconds))
    print("Max seconds:", max(seconds))
    print("Repeat cases:", len(repeat_errors))
    print("Max repeat difference (pp):", max(repeat_errors))

    require(max(prediction_errors) <= 1e-5, "Prediction mismatch")
    require(max(reference_errors) <= 1e-5, "Reference mismatch")
    require(max(additivity_errors) <= 1e-5, "Additivity failure")
    require(group_mismatches == 0, "Group mismatch")
    require(max(repeat_errors) <= 1e-3, "Repeat mismatch")

    print("[HTTP SHAP VERIFICATION] PASS")


if __name__ == "__main__":
    main()
