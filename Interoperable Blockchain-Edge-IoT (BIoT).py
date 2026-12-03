#!/usr/bin/env python3
"""
Corrected discrete-event simulation for:
An Interoperable Blockchain-Edge-IoT (BEIoT) Framework
for Academic Fraud Detection in Kenyan Higher Education

Addresses the concrete code defects listed in the Author Action Response
(PAPER024012-2), items 1, 6, 13, 17, 18 and related implementation notes.

Reproducibility metadata
------------------------
Python          : 3.10+
NumPy           : 1.24+
Seed            : 42 (numpy.random.default_rng)
Event scheduling: uniform timestamps over 90 days, sorted once
Outages         : independent Bernoulli trials (p = 1 - 0.92)
Buffer          : in-memory FIFO deque, hard 6-hour wall-clock window
Consensus batch : every 500 events or end-of-trial
Trials          : 30 independent runs from successive draws of the same RNG
"""

from __future__ import annotations

import hashlib
import sys
import time
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np

# ---------------------------------------------------------------------------
# Exact parameters from Tables 1 & 2 of the manuscript
# ---------------------------------------------------------------------------
NUM_UNIVERSITIES       = 10
STUDENT_POPULATION     = 120_000
NETWORK_UPTIME         = 0.92
FRAUD_RATE             = 0.08
NUM_VALIDATORS         = 31
CONSENSUS_QUORUM       = 21          # ⌈(2n+1)/3⌉
TRUST_THRESHOLD_TAU    = 0.65
MAX_EDGE_BUFFER_SEC    = 6 * 3600    # strict 6-hour window
SIMULATION_DAYS        = 90
W1, W2, W3             = 0.5, 0.3, 0.2
EMA_LAMBDA             = 0.2
EPSILON                = 1e-6
NUM_TRIALS             = 30
RNG_SEED               = 42

# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------
@dataclass
class Event:
    student_id: int
    institution_id: int
    event_type: str
    timestamp: float                 # seconds from simulation start
    biometric_conf: float            # B ∈ [0,1]
    inter_arrival: float             # Δt
    sensor_health: float             # 1 = healthy, 0 = failed
    is_fraudulent: bool
    trust_score: float = 0.0
    hashed: Optional[str] = None
    buffered: bool = False
    buffer_entry_time: Optional[float] = None


@dataclass
class EdgeGateway:
    institution_id: int
    buffer: Deque[Event] = field(default_factory=deque)
    student_ema: Dict[int, float] = field(default_factory=dict)
    last_arrival: Dict[int, float] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Core algorithms (Section 3.4 + Algorithm A1) – corrected
# ---------------------------------------------------------------------------
def compute_behavioural_deviation(
    gateway: EdgeGateway,
    student_id: int,
    current_time: float,
    delta_t: float,
) -> float:
    """EMA update and bounded deviation D ∈ [0,1]."""
    if student_id not in gateway.student_ema:
        gateway.student_ema[student_id] = delta_t
        gateway.last_arrival[student_id] = current_time
        return 0.0

    mu_prev = gateway.student_ema[student_id]
    mu_t = EMA_LAMBDA * delta_t + (1.0 - EMA_LAMBDA) * mu_prev
    gateway.student_ema[student_id] = mu_t
    gateway.last_arrival[student_id] = current_time

    # Explicit bound required by the Author Action Response
    D = min(1.0, abs(delta_t - mu_t) / (mu_t + EPSILON))
    return D


def trust_score(B: float, D: float, sensor_health: float) -> float:
    """
    Correct polarity:
        S  = sensor-fault severity = 1 - sensor_health   (0 = healthy)
        T  = w1*B + w2*(1-D) + w3*(1-S)
    """
    S = 1.0 - sensor_health
    T = W1 * B + W2 * (1.0 - D) + W3 * (1.0 - S)
    return float(np.clip(T, 0.0, 1.0))


def hash_event(event: Event, nonce: bytes) -> str:
    payload = (
        f"{event.student_id}|{event.institution_id}|{event.event_type}|"
        f"{event.timestamp}|{event.biometric_conf}|{event.sensor_health}"
    )
    h = hashlib.sha256()
    h.update(payload.encode())
    h.update(nonce)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Simulator
# ---------------------------------------------------------------------------
class BEIoTSimulator:
    def __init__(self, seed: int = RNG_SEED):
        self.rng = np.random.default_rng(seed)
        self.gateways = {
            i: EdgeGateway(institution_id=i) for i in range(NUM_UNIVERSITIES)
        }
        self.ledger: List[Event] = []

    def generate_event(self, t: float) -> Event:
        inst = int(self.rng.integers(0, NUM_UNIVERSITIES))
        student = int(self.rng.integers(0, STUDENT_POPULATION // NUM_UNIVERSITIES))
        is_fraud = bool(self.rng.random() < FRAUD_RATE)

        if is_fraud:
            B = float(self.rng.uniform(0.05, 0.45))
            health = float(self.rng.uniform(0.1, 0.55))   # poorer health
            delta_t = float(self.rng.uniform(0.1, 45.0))
        else:
            B = float(self.rng.uniform(0.85, 0.99))
            health = float(self.rng.uniform(0.90, 1.00))
            delta_t = max(0.5, float(self.rng.normal(8.0, 2.5)))

        etype = str(
            self.rng.choice(
                ["attendance", "exam_signin", "result_submit"],
                p=[0.5, 0.3, 0.2],
            )
        )
        return Event(
            student_id=student,
            institution_id=inst,
            event_type=etype,
            timestamp=t,
            biometric_conf=B,
            inter_arrival=delta_t,
            sensor_health=health,
            is_fraudulent=is_fraud,
        )

    def process_event(
        self, event: Event, network_up: bool, current_sim_time: float
    ) -> Tuple[Optional[Event], bool]:
        """
        Returns (event_or_None, is_candidate_for_ledger).
        Below-threshold events are never candidates (manual-review gate).
        """
        gw = self.gateways[event.institution_id]

        D = compute_behavioural_deviation(
            gw, event.student_id, event.timestamp, event.inter_arrival
        )
        T = trust_score(event.biometric_conf, D, event.sensor_health)
        event.trust_score = T

        # Manual-review gate (Algorithm A1)
        if T < TRUST_THRESHOLD_TAU:
            return event, False          # flagged, not submitted

        # Hash only events that pass the gate
        nonce = self.rng.bytes(8)
        event.hashed = hash_event(event, nonce)

        if not network_up:
            event.buffered = True
            event.buffer_entry_time = current_sim_time
            gw.buffer.append(event)
            return None, False

        return event, True

    def flush_buffers(self, current_sim_time: float) -> List[Event]:
        """
        Release only events still inside the 6-hour window.
        Older events are permanently dropped (not committed).
        """
        released: List[Event] = []
        for gw in self.gateways.values():
            keep: Deque[Event] = deque()
            while gw.buffer:
                ev = gw.buffer.popleft()
                age = current_sim_time - (ev.buffer_entry_time or 0.0)
                if age <= MAX_EDGE_BUFFER_SEC:
                    released.append(ev)
                # else: drop – outside the declared buffering window
            gw.buffer = keep
        return released

    def consensus(self, candidates: List[Event]) -> List[Event]:
        committed = []
        for ev in candidates:
            votes = int(self.rng.binomial(NUM_VALIDATORS, 0.97))
            if votes >= CONSENSUS_QUORUM:
                committed.append(ev)
        return committed

    def run_trial(self) -> Dict:
        n_events = int(STUDENT_POPULATION * 3.5)
        times = np.sort(self.rng.uniform(0.0, SIMULATION_DAYS * 86400.0, n_events))
        outage_mask = self.rng.random(n_events) > NETWORK_UPTIME

        tp = tn = fp = fn = 0
        latencies: List[float] = []
        pending: List[Event] = []

        for i, t in enumerate(times):
            ev = self.generate_event(float(t))
            network_up = not bool(outage_mask[i])

            processed, is_candidate = self.process_event(ev, network_up, float(t))

            # Classification is performed on every generated event
            predicted_fraud = ev.trust_score < TRUST_THRESHOLD_TAU
            if ev.is_fraudulent and predicted_fraud:
                tp += 1
            elif (not ev.is_fraudulent) and (not predicted_fraud):
                tn += 1
            elif (not ev.is_fraudulent) and predicted_fraud:
                fp += 1
            else:
                fn += 1

            if is_candidate and processed is not None:
                pending.append(processed)

            # Periodic flush + consensus
            if i % 500 == 0 or i == n_events - 1:
                # Release only still-valid buffered events
                pending.extend(self.flush_buffers(float(t)))

                if pending:
                    t0 = time.perf_counter()
                    committed = self.consensus(pending)
                    lat_ms = (time.perf_counter() - t0) * 1000.0
                    latencies.append(lat_ms)
                    self.ledger.extend(committed)
                    pending.clear()

        total = tp + tn + fp + fn
        accuracy  = (tp + tn) / total if total else 0.0
        precision = tp / (tp + fp) if (tp + fp) else 0.0
        recall    = tp / (tp + fn) if (tp + fn) else 0.0
        f1        = (
            2 * precision * recall / (precision + recall)
            if (precision + recall)
            else 0.0
        )

        return {
            "accuracy": accuracy * 100.0,
            "precision": precision * 100.0,
            "recall": recall * 100.0,
            "f1": f1 * 100.0,
            "tp": tp,
            "tn": tn,
            "fp": fp,
            "fn": fn,
            "latency_mean_ms": float(np.mean(latencies)) if latencies else 0.0,
            "latency_std_ms": float(np.std(latencies)) if latencies else 0.0,
            "n_latencies": len(latencies),
        }

    def run_experiment(self) -> None:
        results = defaultdict(list)
        all_tp = all_tn = all_fp = all_fn = 0

        print("BEIoT corrected simulation – 30 trials")
        print(f"Python {sys.version.split()[0]}  |  NumPy {np.__version__}")
        print(f"Seed = {RNG_SEED}  |  Buffer window = {MAX_EDGE_BUFFER_SEC}s")
        print("-" * 72)

        for trial in range(NUM_TRIALS):
            self.ledger.clear()
            for gw in self.gateways.values():
                gw.buffer.clear()
                gw.student_ema.clear()
                gw.last_arrival.clear()

            m = self.run_trial()
            for k, v in m.items():
                results[k].append(v)

            all_tp += m["tp"]
            all_tn += m["tn"]
            all_fp += m["fp"]
            all_fn += m["fn"]

            print(
                f"Trial {trial+1:2d}: "
                f"Acc={m['accuracy']:5.1f}%  "
                f"F1={m['f1']:5.1f}%  "
                f"Lat={m['latency_mean_ms']:6.1f}±{m['latency_std_ms']:5.1f} ms  "
                f"TP={m['tp']} FN={m['fn']}"
            )

        print("\n=== Aggregated results (mean ± std over 30 trials) ===")
        print(
            f"Accuracy   : {np.mean(results['accuracy']):6.2f} ± "
            f"{np.std(results['accuracy']):.2f} %"
        )
        print(
            f"Precision  : {np.mean(results['precision']):6.2f} ± "
            f"{np.std(results['precision']):.2f} %"
        )
        print(
            f"Recall     : {np.mean(results['recall']):6.2f} ± "
            f"{np.std(results['recall']):.2f} %"
        )
        print(
            f"F1-Score   : {np.mean(results['f1']):6.2f} ± "
            f"{np.std(results['f1']):.2f} %"
        )
        print(
            f"Latency    : {np.mean(results['latency_mean_ms']):6.2f} ± "
            f"{np.mean(results['latency_std_ms']):.2f} ms "
            f"(trial-level std reported)"
        )

        print("\n=== Confusion-matrix totals (summed over 30 trials) ===")
        print(f"TP = {all_tp:,}")
        print(f"TN = {all_tn:,}")
        print(f"FP = {all_fp:,}")
        print(f"FN = {all_fn:,}")
        print(
            f"Total events classified = {all_tp + all_tn + all_fp + all_fn:,}"
        )


# ---------------------------------------------------------------------------
if __name__ == "__main__":
    sim = BEIoTSimulator(seed=RNG_SEED)
    sim.run_experiment()
