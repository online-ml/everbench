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

**Observation week**:
The Monday-to-Monday UTC interval in which Everbench accepts an observation.
A later resolution belongs to the observation's week.

**Resolution readiness**:
The point at which Everbench has both an observation and its final outcome available to the learner.

**Archive week**:
The immutable record of a task's observations for one completed observation week and their resolutions.

**Model snapshot**

A durable checkpoint of the learned model state and the last processed ready-queue sequence. The learner uses it to resume after a restart.
