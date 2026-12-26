# Resolve observations and replay delayed targets

An observation resolves to a known target or an explicitly unavailable target. Weekly archives keep both outcomes so backtests can account for feed gaps. Only known targets contribute to scoring and learning. Each task defines its target horizon and the default outcome at the deadline.

Backtests use River's `stream.simulate_qa` to reveal due targets before the next observation, even when timestamps match. Replay retains only predictions with pending targets.
