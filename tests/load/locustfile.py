"""
locustfile.py  -  COM774 CW2: load test for the prediction API (Locust)

Simulates many CI systems calling the API at the same time:
  most calls score 1 build (a single CI build about to start),
  some score a batch of 100 builds, and some only check /health.
At the end it checks two service targets and sets the exit code, so CI can block a slow release:
  p95 response time <= MAX_P95_MS (default 500 ms)   and   failure rate <= MAX_FAIL_RATIO (default 1%)

Run against the Docker container (started with -e API_KEY=demo-key-123):
  With charts (good for screenshots):  locust -f tests/load/locustfile.py --host http://127.0.0.1:8000
                                       then open http://localhost:8089
  Headless with a report:              locust -f tests/load/locustfile.py --host http://127.0.0.1:8000 --headless -u 50 -r 10 -t 1m --html reports/load_50_users.html
"""

import os

from locust import HttpUser, between, events, task

API_KEY = os.environ.get("LOAD_TEST_API_KEY", "demo-key-123")
MAX_P95_MS = float(os.environ.get("MAX_P95_MS", "500"))
MAX_FAIL_RATIO = float(os.environ.get("MAX_FAIL_RATIO", "0.01"))


class CISystemUser(HttpUser):
    # each simulated user waits 0.5-1.5 seconds between requests
    wait_time = between(0.5, 1.5)

    def on_start(self):
        example = self.client.get("/example").json()
        one_build = example["builds"][0]
        self.single = {"builds": [one_build]}
        self.batch = {"builds": [one_build] * 100}
        self.headers = {"x-api-key": API_KEY}

    @task(10)
    def predict_one_build(self):
        self.client.post("/predict", json=self.single, headers=self.headers, name="/predict (1 build)")

    @task(2)
    def predict_batch_of_100(self):
        self.client.post("/predict", json=self.batch, headers=self.headers, name="/predict (100 builds)")

    @task(1)
    def health_check(self):
        self.client.get("/health")


@events.quitting.add_listener
def check_service_targets(environment, **kwargs):
    total = environment.stats.total
    p95 = total.get_response_time_percentile(0.95) or 0
    fail_ratio = total.fail_ratio
    print("\n===== LOAD TEST RESULT =====")
    print("Requests: %d   Failures: %d   Requests/second: %.1f"
          % (total.num_requests, total.num_failures, total.total_rps))
    print("Median: %.0f ms   p95: %.0f ms   (target <= %.0f ms)"
          % (total.median_response_time, p95, MAX_P95_MS))
    print("Failure rate: %.2f%%   (target <= %.2f%%)" % (fail_ratio * 100, MAX_FAIL_RATIO * 100))
    if p95 > MAX_P95_MS or fail_ratio > MAX_FAIL_RATIO:
        print("LOAD TEST: FAILED")
        environment.process_exit_code = 1
    else:
        print("LOAD TEST: PASSED")
        environment.process_exit_code = 0
