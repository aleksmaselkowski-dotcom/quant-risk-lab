# Architecture

The lab separates reusable implementation from learning artifacts.

- `src/quant_risk_lab`: reviewed, tested functions suitable for reuse.
- `modules`: theory notes, exercises, and module-specific project briefs.
- `notebooks`: exploration and communication; reusable logic must migrate to `src`.
- `examples`: short executable demonstrations.
- `tests`: unit and later integration/property tests.
- `data`: local-only datasets with provenance documented in a data card.

## Dependency direction

Notebooks and examples may import from `src`. Library code must never import from notebooks or modules. Modules may share primitives from `foundations`, but domain-specific code should remain isolated until a stable abstraction emerges.

## Extraction rule

Extract a module into a separate repository only when it has its own release cycle, users, deployment target, or substantial independent documentation. Preserve this repository as the learning index and link to the extracted project.
