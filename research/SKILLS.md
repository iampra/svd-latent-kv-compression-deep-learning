# Research roles and reviewed online skill provenance

The user requested online skills for research design, statistics, review and
storytelling. Four MIT-licensed skills were installed using the local
skill-installer from K-Dense-AI/scientific-agent-skills, pinned to commit
`593377bb048752abb0152deab9fbb1083a6087df`:

| Role | Skill | Applied guidance |
|---|---|---|
| Methodology | [scientific-critical-thinking](https://github.com/K-Dense-AI/scientific-agent-skills/blob/593377bb048752abb0152deab9fbb1083a6087df/skills/scientific-critical-thinking/SKILL.md) | Specify unit, comparator and estimand; expose confounders; distinguish observation, inference and causal mechanism |
| Statistics | [statistical-analysis](https://github.com/K-Dense-AI/scientific-agent-skills/blob/593377bb048752abb0152deab9fbb1083a6087df/skills/statistical-analysis/SKILL.md) | Prespecify contrasts; paired evaluation units; effect sizes and uncertainty; no token/seed pseudo-replication or invented significance |
| Critical audit | [peer-review](https://github.com/K-Dense-AI/scientific-agent-skills/blob/593377bb048752abb0152deab9fbb1083a6087df/skills/peer-review/SKILL.md) | Claim/evidence alignment and actionable limitations; no impersonated independent reviewer or publication decision |
| Narrative | [scientific-writing](https://github.com/K-Dense-AI/scientific-agent-skills/blob/593377bb048752abb0152deab9fbb1083a6087df/skills/scientific-writing/SKILL.md) | Start with the hypothesis; preserve negative/inconclusive outcomes; bind numbers to artifacts; retain draft status and human verification needs |

These are procedural aids, not evidence that the study or skills are empirically
optimal. Their paper itself states it reports no task-level evaluation. No
outside agent, journal reviewer or editor has independently reviewed this work.
The audit is an AI-assisted self-review of a user-authorized repository, not a
formal journal peer-review report. No private manuscript was uploaded to a
third-party review, writing or image service. No paid model APIs were used.

The statistical analysis here uses explicit NumPy paired descriptive bootstrap
calculations, not the skill's optional parametric/Bayesian dependency stack.
Its uncertainty assumptions and limited scope are documented alongside results.
Human source verification and publication approval are not fabricated; the
scientific-writing gate for a submission-ready manuscript remains unsatisfied.

The OpenAI Docs skill was consulted to distinguish local speech-model research
from hosted transcription API usage. The experiment runs open-weight Whisper-tiny
locally; it does not call the Whisper API or use API deprecation status as a
statement about local model files.

Skill-library citation, metadata checked against the current arXiv record:
Kassis, T., Agarwal, V., He, Y., Patel, D., and Brueckner, A. M. (2026).
*Scientific Agent Skills: A Library of Procedural Knowledge for Research Agents*.
https://doi.org/10.48550/arXiv.2609.00065 (record observed as version 2).
