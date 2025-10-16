
---

# 2 — Privacy-aware Analytics (differential privacy) (dp_analytics.py)

**File:** `src/dp_analytics.py`
```python
#!/usr/bin/env python3
"""
Differentially-private Analytics Demo - dp_analytics.py

- Computes private sums and means via Laplace mechanism
- Budget accounting (simple composition)
- Notebook-friendly functions (CLI demo included)
"""

import math
import random
import json
import time
from typing import List

def laplace(scale):
    u = random.random() - 0.5
    return -scale * math.copysign(1.0, u) * math.log(1 - 2 * abs(u))

class PrivacyAccountant:
    def __init__(self, total_epsilon):
        self.total = total_epsilon
        self.consumed = 0.0

    def charge(self, eps):
        if self.consumed + eps > self.total:
            raise ValueError("Privacy budget exceeded")
        self.consumed += eps
        return True

    def remaining(self):
        return self.total - self.consumed

class DPAggregator:
    def __init__(self, accountant: PrivacyAccountant, sensitivity=1.0):
        self.accountant = accountant
        self.sensitivity = sensitivity

    def dp_sum(self, values: List[float], epsilon: float):
        self.accountant.charge(epsilon)
        true_sum = sum(values)
        scale = self.sensitivity / epsilon
        return true_sum + laplace(scale)

    def dp_mean(self, values: List[float], epsilon: float):
        if not values:
            return None
        noisy_sum = self.dp_sum(values, epsilon * 0.7)
        # allocate some budget to count
        eps_count = epsilon * 0.3
        self.accountant.charge(eps_count)
        noisy_count = len(values) + laplace(1.0 / eps_count)
        return noisy_sum / max(1.0, noisy_count)

def demo():
    acct = PrivacyAccountant(1.0)
    dp = DPAggregator(acct)
    data = [random.uniform(10, 100) for _ in range(200)]
    print("Remaining budget:", acct.remaining())
    print("DP mean (eps=0.5):", dp.dp_mean(data, 0.5))
    print("Remaining budget:", acct.remaining())

if __name__ == "__main__":
    demo()
