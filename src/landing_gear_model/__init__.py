from dataclasses import dataclass
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt


# -----------------------------
# SECTION B — SCENARIO MODEL
# -----------------------------
@dataclass
class Scenario:
    name: str
    deploy_distance: float
    nominal_speed: float
    pressure_factor: float
    temperature_factor: float
    friction_factor: float
    sensor_delay: float


def main() -> None:
    # -----------------------------
    # SECTION A — REQUIREMENTS
    # -----------------------------
    TIMEOUT_SEC = 8.0

    REQ = pd.DataFrame([
        {
            "ReqID": "REQ-01",
            "Statement": "The landing gear shall achieve LOCKED within 8.0 seconds.",
            "Metric": "DeployTime_sec",
            "Operator": "<=",
            "Threshold": TIMEOUT_SEC
        },
        {
            "ReqID": "REQ-02",
            "Statement": "The system shall end in LOCKED under nominal conditions.",
            "Metric": "IsLocked",
            "Operator": "==",
            "Threshold": 1
        },
        {
            "ReqID": "REQ-03",
            "Statement": "The system shall declare FAULT if lock is not achieved within timeout.",
            "Metric": "TimeoutFaultTriggered",
            "Operator": "==",
            "Threshold": 1
        }
    ])

    scenarios = [
        Scenario("Nominal", 1.0, 0.16, 1.00, 1.00, 1.00, 0.20),
        Scenario("Low Pressure", 1.0, 0.16, 0.80, 1.00, 1.00, 0.20),
        Scenario("Cold Operation", 1.0, 0.16, 1.00, 0.85, 1.00, 0.30),
        Scenario("Combined Degradation", 1.0, 0.16, 0.80, 0.85, 0.90, 0.35)
    ]

    # -----------------------------
    # SECTION C — DETERMINISTIC MODEL
    # -----------------------------
    def run_model(s: Scenario) -> dict:
        """
        Simplified behavioural approximation:
        DeployTime = Distance / EffectiveSpeed + SensorDelay

        EffectiveSpeed is reduced by operating factors.
        This is a first-order engineering approximation rather than a full physics model.
        """
        effective_speed = (
            s.nominal_speed
            * s.pressure_factor
            * s.temperature_factor
            * s.friction_factor
        )

        deploy_time = s.deploy_distance / effective_speed + s.sensor_delay
        requirement_met = deploy_time <= TIMEOUT_SEC
        timeout_fault = 0 if requirement_met else 1
        end_state = "LOCKED" if requirement_met else "FAULT"

        return {
            "ScenarioName": s.name,
            "EffectiveSpeed": effective_speed,
            "DeployTime_sec": deploy_time,
            "MarginToTimeout": TIMEOUT_SEC - deploy_time,
            "MeetsTimeoutRequirement": requirement_met,
            "IsLocked": int(requirement_met),
            "TimeoutFaultTriggered": timeout_fault,
            "EndState": end_state
        }

    deterministic = pd.DataFrame([run_model(s) for s in scenarios])

    # Tidy deterministic output
    deterministic["DeployTime_sec"] = deterministic["DeployTime_sec"].round(2)
    deterministic["MarginToTimeout"] = deterministic["MarginToTimeout"].round(2)
    deterministic["EffectiveSpeed"] = deterministic["EffectiveSpeed"].round(3)

    print("\n=== Scenario Results ===")
    print(deterministic)

    # -----------------------------
    # SECTION D — NOMINAL EVIDENCE
    # -----------------------------
    evidence = deterministic.loc[deterministic["ScenarioName"] == "Nominal"].iloc[0]

    print("\n=== Evidence (Nominal Scenario) ===")
    print(evidence[["DeployTime_sec", "IsLocked", "TimeoutFaultTriggered"]])

    # -----------------------------
    # SECTION E — VERIFICATION MATRIX
    # -----------------------------
    def check(obs, op, thr):
        if op == "<=":
            return obs <= thr
        if op == "==":
            return obs == thr
        return False

    records = []

    for _, r in REQ.iterrows():
        obs = evidence[r["Metric"]]
        records.append({
            "ReqID": r["ReqID"],
            "Metric": r["Metric"],
            "Observed": obs,
            "Operator": r["Operator"],
            "Threshold": r["Threshold"],
            "Pass": check(obs, r["Operator"], r["Threshold"])
        })

    verification = pd.DataFrame(records)

    print("\n=== Verification Matrix ===")
    print(verification)

    # -----------------------------
    # SECTION F — MONTE CARLO
    # -----------------------------
    rng = np.random.default_rng(42)
    N = 10000

    mc = []

    for s in scenarios:
        for _ in range(N):
            pressure = max(0.5, rng.normal(s.pressure_factor, 0.03))
            temp = max(0.5, rng.normal(s.temperature_factor, 0.03))
            friction = max(0.5, rng.normal(s.friction_factor, 0.02))
            delay = max(0.0, rng.normal(s.sensor_delay, 0.03))

            effective_speed = s.nominal_speed * pressure * temp * friction
            deploy_time = s.deploy_distance / effective_speed + delay

            mc.append({
                "ScenarioName": s.name,
                "DeployTime_sec": deploy_time,
                "Pass": deploy_time <= TIMEOUT_SEC
            })

    mc_df = pd.DataFrame(mc)

    print("\n=== Monte Carlo Sample Output ===")
    print(mc_df.head())

    # -----------------------------
    # SECTION G — MONTE CARLO SUMMARY
    # -----------------------------
    summary = (
        mc_df.groupby("ScenarioName")["DeployTime_sec"]
        .agg(["mean", "std"])
        .round(2)
    )

    print("\n=== Monte Carlo Summary Statistics ===")
    print(summary)

    pass_rate_numeric = (mc_df.groupby("ScenarioName")["Pass"].mean() * 100).round(1)
    pass_rate_display = pass_rate_numeric.astype(str) + "%"

    print("\n=== Requirement Pass Rates (%) ===")
    print(pass_rate_display)

    # -----------------------------
    # SECTION H — PLOTS
    # -----------------------------
    # Deterministic scenario comparison
    plt.figure()
    plt.bar(deterministic["ScenarioName"], deterministic["DeployTime_sec"])
    plt.axhline(TIMEOUT_SEC, linestyle="--", color="black", label="Requirement Threshold")
    plt.ylabel("Deploy Time (sec)")
    plt.title("Scenario Deployment Time Comparison")
    plt.xticks(rotation=20)
    plt.legend()
    plt.grid(True, axis="y", alpha=0.3)
    plt.show()

    # Margin to requirement
    plt.figure()
    plt.bar(deterministic["ScenarioName"], deterministic["MarginToTimeout"])
    plt.axhline(0, color="black")
    plt.ylabel("Margin to Requirement (sec)")
    plt.title("Safety Margin to Timeout")
    plt.xticks(rotation=20)
    plt.grid(True, axis="y", alpha=0.3)
    plt.show()

    # Density comparison plot
    plt.figure()
    for s in mc_df["ScenarioName"].unique():
        mc_df.loc[mc_df["ScenarioName"] == s, "DeployTime_sec"].plot(kind="kde", label=s)

    plt.axvline(TIMEOUT_SEC, linestyle="--", color="black", label="Requirement Threshold")
    plt.xlabel("Deploy Time (sec)")
    plt.title("Monte Carlo Deployment Time Distribution")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.show()

    # Pass rate comparison
    plt.figure()
    pass_rate_numeric.plot(kind="bar")
    plt.ylabel("Pass Rate (%)")
    plt.title("Probability of Meeting Requirement")
    plt.grid(True, axis="y", alpha=0.3)
    plt.show()

    # -----------------------------
    # SECTION I — MINI MBSE REPORT
    # -----------------------------
    for s in mc_df["ScenarioName"].unique():
        subset = mc_df.loc[mc_df["ScenarioName"] == s, "DeployTime_sec"]

        mean_time = subset.mean()
        std_time = subset.std()
        prob = (subset <= TIMEOUT_SEC).mean()

        print("\n--- Mini MBSE Report ---")
        print("Scenario:", s)
        print(f"Mean Deploy Time: {mean_time:.2f} sec")
        print(f"Std Dev: {std_time:.2f} sec")
        print(f"Probability DeployTime <= {TIMEOUT_SEC:.1f} sec: {prob*100:.1f}%")

        if prob > 0.95:
            print("Requirement Confidence: HIGH")
        elif prob > 0.75:
            print("Requirement Confidence: MODERATE")
        else:
            print("Requirement Confidence: LOW")