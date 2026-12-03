import argparse
from urllib.parse import urlsplit

import httpx


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--base-url",
        default="http://127.0.0.1:8001"
    )
    args = parser.parse_args()

    url = urlsplit(args.base_url)

    if (
        url.scheme != "http"
        or url.hostname not in ("127.0.0.1", "::1")
        or url.username is not None
        or url.password is not None
        or url.path not in ("", "/")
        or url.query
        or url.fragment
    ):
        raise ValueError("Local API address required")

    sentinel = "SYNTHETIC_PRIVATE_VALUE"

    cases = [
        ("/predict", {}),
        ("/predict", {"subject_id": sentinel}),
        ("/predict", {sentinel: sentinel}),
        ("/explain", {"subject_id": sentinel}),
        ("/predict-with-explanation", {"subject_id": sentinel})
    ]

    with httpx.Client(
        base_url=args.base_url,
        timeout=30,
        trust_env=False,
        follow_redirects=False
    ) as client:
        for i, (endpoint, payload) in enumerate(cases, 1):
            response = client.post(endpoint, json=payload)

            assert response.status_code == 422
            assert sentinel not in response.text

            for error in response.json()["detail"]:
                assert set(error) == {"loc", "msg", "type"}
                assert error["msg"] == "Invalid request input"

            print(f"Case {i}: PASS")

    print("[VALIDATION PRIVACY VERIFICATION] PASS")


if __name__ == "__main__":
    main()
