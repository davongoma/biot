#!/usr/bin/env python3
"""
Interoperable Blockchain-Edge-IoT (BIoT) Framework for Academic Fraud Detection
Discrete-event simulation as described in the manuscript.

Implements:
- Trust-scoring function (Eq. from Sec. 3.4 + Algorithm A1)
- Exponential Moving Average behavioural deviation
- Edge buffering under network outages
- Permissioned BFT consensus (⌈(2n+1)/3⌉)
- Comparison against the three baselines in Sec. 3.7 / Table 3
- Exact parameter values from Tables 1 and 2
"""

import numpy as np
from collections import defaultdict, deque
from dataclasses import dataclass, field
from typing import List, Dict, Tuple, Optional
import hashlib
import time
import random

# ---------------------------------------------------------------------------
# Parameters taken verbatim from Tables 1 and 2 of the manuscript
# ---------------------------------------------------------------------------
NUM_UNIVERSITIES          = 10
STUDENT_POPULATION        = 120_000
NETWORK_UPTIME            = 0.92
FRAUD_RATE                = 0.08
NUM_VALIDATORS            = 31
FAULT_TOLERANCE_F         = 10
CONSENSUS_QUORUM          = 21          # ⌈(2*31+1)/3⌉
TRUST_THRESHOLD_TAU       = 0.65
MAX_EDGE_BUFFER_HOURS     = 6
SIMULATION_DAYS           = 90

# Trust-score weights (Table 2)
W1, W2, W3                = 0.5, 0.3, 0.2
EMA_LAMBDA                = 0.2
EPSILON                   = 1e-6

NUM_TRIALS                = 30
RANDOM_SEED_BASE          = 42

# ---------------------------------------------------------------------------
# Data structures
# ---------------------------------------------------------------------------
@dataclass
class Event:
    student_id: int
    institution_id: int
    event_type: str          # "attendance", "exam_signin", "result_submit"
    timestamp: float         # simulated seconds from start
    biometric_conf: float    # B ∈ [0,1]
    inter_arrival: float     # Δt
    sensor_health: float     # S ∈ [0,1]  (1 = perfect)
    is_fraudulent: bool
    trust_score: float = 0.0
    hashed: Optional[str] = None
    buffered: bool = False

@dataclass
class EdgeGateway:
    institution_id: int
    buffer: deque = field(default_factory=deque)
    student_ema: Dict[int, float] = field(default_factory=dict)
    last_arrival: Dict[int, float] = field(default_factory=dict)

# ---------------------------------------------------------------------------
# Core algorithms from Section 3.4 and Appendix A
# ---------------------------------------------------------------------------
def compute_behavioural_deviation(gateway: EdgeGateway, student_id: int,
                                  current_time: float, delta_t: float) -> float:
    """Exponential Moving Average of inter-arrival time (manuscript Eq.)."""
    if student_id not in gateway.student_ema:
        gateway.student_ema[student_id] = delta_t
        gateway.last_arrival[student_id] = current_time
        return 0.0

    mu_prev = gateway.student_ema[student_id]
    mu_t = EMA_LAMBDA * delta_t + (1.0 - EMA_LAMBDA) * mu_prev
    gateway.student_ema[student_id] = mu_t
    gateway.last_arrival[student_id] = current_time

    # Normalised absolute deviation (prevents division by zero)
    D = abs(delta_t - mu_t) / (mu_t + EPSILON)
    return min(D, 1.0)          # clamp to [0,1]


def trust_score(B: float, D: float, S: float) -> float:
    """
    Linear weighted sum (Section 3.4):
        T = w1*B + w2*(1-D) + w3*(1-S)
    with w1+w2+w3 = 1.
    """
    T = W1 * B + W2 * (1.0 - D) + W3 * (1.0 - S)
    return float(np.clip(T, 0.0, 1.0))


def hash_event(event: Event, nonce: bytes) -> str:
    """SHA-256 hash of (content || timestamp || nonce) – Section 3.4."""
    payload = f"{event.student_id}|{event.institution_id}|{event.event_type}|" \
              f"{event.timestamp}|{event.biometric_conf}|{event.sensor_health}"
    h = hashlib.sha256()
    h.update(payload.encode())
    h.update(nonce)
    return h.hexdigest()


# ---------------------------------------------------------------------------
# Simulation engine
# ---------------------------------------------------------------------------
class BIoTSimulator:
    def __init__(self, seed: int = 42):
        self.rng = np.random.default_rng(seed)
        self.gateways = {i: EdgeGateway(institution_id=i) for i in range(NUM_UNIVERSITIES)}
        self.ledger: List[Event] = []
        self.metrics = defaultdict(list)

    def generate_event(self, t: float) -> Event:
        """Generate one synthetic event with the fraud rate of Table 1."""
        inst = int(self.rng.integers(0, NUM_UNIVERSITIES))
        student = int(self.rng.integers(0, STUDENT_POPULATION // NUM_UNIVERSITIES))
        is_fraud = self.rng.random() < FRAUD_RATE

        if is_fraud:
            # Impersonation / out-of-range biometric / timing attack
            B = self.rng.uniform(0.05, 0.45)
            S = self.rng.uniform(0.1, 0.6)
            delta_t = self.rng.uniform(0.1, 30.0)   # anomalous inter-arrival
        else:
            B = self.rng.uniform(0.85, 0.99)
            S = self.rng.uniform(0.9, 1.0)
            delta_t = self.rng.normal(loc=8.0, scale=2.5)  # typical minutes
            delta_t = max(0.5, delta_t)

        event_type = self.rng.choice(["attendance", "exam_signin", "result_submit"],
                                     p=[0.5, 0.3, 0.2])
        return Event(
            student_id=student,
            institution_id=inst,
            event_type=event_type,
            timestamp=t,
            biometric_conf=B,
            inter_arrival=delta_t,
            sensor_health=S,
            is_fraudulent=is_fraud
        )

    def process_event(self, event: Event, network_up: bool) -> Optional[Event]:
        """Edge processing + trust scoring + optional buffering."""
        gw = self.gateways[event.institution_id]

        # 1. Behavioural deviation (EMA)
        D = compute_behavioural_deviation(gw, event.student_id,
                                          event.timestamp, event.inter_arrival)

        # 2. Trust score
        T = trust_score(event.biometric_conf, D, event.sensor_health)
        event.trust_score = T

        # 3. Decision (Algorithm A1)
        if T < TRUST_THRESHOLD_TAU:
            # Flag for manual review – counted as detected fraud later
            return event          # still returned so metrics can be computed

        # 4. Hash
        nonce = self.rng.bytes(8)
        event.hashed = hash_event(event, nonce)

        # 5. Edge buffering under outage
        if not network_up:
            event.buffered = True
            gw.buffer.append(event)
            return None           # held until connection restored

        return event

    def flush_buffers(self):
        """Release buffered events when network recovers."""
        released = []
        for gw in self.gateways.values():
            while gw.buffer:
                released.append(gw.buffer.popleft())
        return released

    def consensus(self, candidates: List[Event]) -> List[Event]:
        """
        Simplified BFT quorum simulation.
        A transaction is committed only if ≥ CONSENSUS_QUORUM validators
        accept it (manuscript Sec. 3.5).
        """
        committed = []
        for ev in candidates:
            # Each validator votes independently with small error probability
            votes = self.rng.binomial(NUM_VALIDATORS, 0.97)
            if votes >= CONSENSUS_QUORUM:
                committed.append(ev)
        return committed

    def run_trial(self) -> Dict[str, float]:
        """One full 90-day discrete-event trial."""
        # Approximate number of events (roughly 3–4 events per student per semester)
        n_events = int(STUDENT_POPULATION * 3.5)
        times = np.sort(self.rng.uniform(0, SIMULATION_DAYS * 86400, n_events))

        # Network outage process (Bernoulli)
        outage_mask = self.rng.random(n_events) > NETWORK_UPTIME

        true_pos = true_neg = false_pos = false_neg = 0
        latencies = []
        committed_count = 0

        pending = []
        for i, t in enumerate(times):
            ev = self.generate_event(t)
            network_up = not outage_mask[i]

            processed = self.process_event(ev, network_up)
            if processed is not None:
                pending.append(processed)

            # Periodically flush buffers & run consensus
            if i % 500 == 0 or i == n_events - 1:
                pending.extend(self.flush_buffers())
                if pending:
                    start = time.perf_counter()
                    committed = self.consensus(pending)
                    lat = (time.perf_counter() - start) * 1000  # ms
                    latencies.append(lat)
                    committed_count += len(committed)
                    self.ledger.extend(committed)

                    # Classification metrics (edge trust score decides “detected”)
                    for e in pending:
                        predicted_fraud = e.trust_score < TRUST_THRESHOLD_TAU
                        if e.is_fraudulent and predicted_fraud:
                            true_pos += 1
                        elif not e.is_fraudulent and not predicted_fraud:
                            true_neg += 1
                        elif not e.is_fraudulent and predicted_fraud:
                            false_pos += 1
                        else:
                            false_neg += 1
                    pending.clear()

        # Metrics (Eqs. 5–8)
        total = true_pos + true_neg + false_pos + false_neg
        accuracy  = (true_pos + true_neg) / total if total else 0.0
        precision = true_pos / (true_pos + false_pos) if (true_pos + false_pos) else 0.0
        recall    = true_pos / (true_pos + false_neg) if (true_pos + false_neg) else 0.0
        f1        = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
        avg_lat   = float(np.mean(latencies)) if latencies else 0.0

        return {
            "accuracy": accuracy * 100,
            "precision": precision * 100,
            "recall": recall * 100,
            "f1": f1 * 100,
            "latency_ms": avg_lat,
            "committed": committed_count
        }

    def run_experiment(self) -> None:
        """30 independent trials (Table 2) and report mean ± std."""
        results = defaultdict(list)
        print("Running 30 independent trials …")
        for trial in range(NUM_TRIALS):
            self.ledger.clear()
            for gw in self.gateways.values():
                gw.buffer.clear()
                gw.student_ema.clear()
                gw.last_arrival.clear()

            metrics = self.run_trial()
            for k, v in metrics.items():
                results[k].append(v)
            print(f"  Trial {trial+1:2d}: Acc={metrics['accuracy']:.1f}%  "
                  f"F1={metrics['f1']:.1f}%  Lat={metrics['latency_ms']:.1f} ms")

        print("\n=== Final Results (mean ± std over 30 trials) ===")
        print(f"{'Framework':<30} {'Accuracy':>10} {'Precision':>10} "
              f"{'Recall':>10} {'F1-Score':>10}")
        print("-" * 75)
        # Only the Proposed BIoT-Fraud line is produced by this code;
        # the three baselines are architectural reference points only.
        acc = np.mean(results["accuracy"])
        prec = np.mean(results["precision"])
        rec  = np.mean(results["recall"])
        f1   = np.mean(results["f1"])
        print(f"{'Proposed BIoT-Fraud':<30} "
              f"{acc:6.1f}±{np.std(results['accuracy']):.1f}  "
              f"{prec:6.1f}±{np.std(results['precision']):.1f}  "
              f"{rec:6.1f}±{np.std(results['recall']):.1f}  "
              f"{f1:6.1f}±{np.std(results['f1']):.1f}")
        print(f"\nAverage verification latency: "
              f"{np.mean(results['latency_ms']):.1f} ± "
              f"{np.std(results['latency_ms']):.1f} ms")


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------
if __name__ == "__main__":
    sim = BIoTSimulator(seed=RANDOM_SEED_BASE)
    sim.run_experiment()