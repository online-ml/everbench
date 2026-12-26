# Everbench

Everbench evaluates models against continuously arriving observations.

## Live benchmarks

**Observation**:
A prediction request containing the information available at its forecast origin.
_Avoid_: Training row, labelled sample

**Resolution**:
The final outcome of an observation: a known target or an explicitly unavailable target. Pending observations have no resolution yet.
_Avoid_: Default negative, expired event

**Forecast origin**:
The moment at which the observation's input was measured. It determines the forecast's target time, independently of when processing completes.
_Avoid_: Insertion time

**Archive week**

One immutable Parquet file per task for each completed UTC availability week. Backtests reveal targets at their original availability times.

**Model snapshot**

A durable checkpoint of the learned model state and the last processed ready-queue sequence. The learner uses it to resume after a restart.
