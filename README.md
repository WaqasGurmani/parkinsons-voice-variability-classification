# Parkinson's Voice Variability Classification

## Research question

Does adding across-recording acoustic standard deviation (SD) to participant-level mean acoustic features improve Parkinson's disease classification using UCI dataset #470?

## Objectives

- Establish a participant-level classification baseline using mean acoustic features.
- Compare that baseline with a feature set that adds across-recording SD for each acoustic feature.
- Assess whether adding SD improves classification under the same evaluation conditions.

## Planned methodology

The planned comparison uses one feature vector per participant. The baseline summarizes each acoustic feature by its mean across that participant's recordings. The comparison feature set includes those same means and adds each feature's SD across the recordings. Both feature sets will be evaluated using the same participant-level partitions and evaluation criteria defined in the approved protocol.

The [experimental protocol placeholder](docs/experimental_protocol_v1.md) records the status of the protocol. The complete approved protocol will be provided separately.

## Repository structure

| Directory | Purpose |
| --- | --- |
| `data/` | Local dataset storage. Contents are ignored by Git except for the directory placeholder. |
| `notebooks/` | Research notebooks. |
| `src/` | Reusable Python source code. |
| `results/` | Local generated outputs. Contents are ignored by Git except for the directory placeholder. |
| `docs/` | Protocol and research documentation. |
