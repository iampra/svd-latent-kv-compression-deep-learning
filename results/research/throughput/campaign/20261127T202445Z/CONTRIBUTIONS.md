# Contributions (evidence-based; to be confirmed by the people involved)

Git author fields show who committed, not who designed, wrote or ran something.
Human contributors must confirm any manuscript contribution statement.

| Contributor | Evidence in the repository | Role supported by that evidence |
|---|---|---|
| Teammate committing as `yashdive` | `results/opt/opt-1p3b`, `results/opt/opt-2p7b`, `opt/` pipeline (commits `d13d808`, `52e3e5a`, `1e0d1b4`) | OPT pipeline and the OPT-1.3B/2.7B GPU runs (runs executed on host `Fumetsu`, Oct 25-27) |
| Contributor committing as `anandteertha` | 31 commits on the research branch incl. CPU studies, static deployment, speech/video, report tooling, the throughput benchmark, GPU guard and agent briefs | Research design and most CPU-era implementation and reporting; whether AI tools assisted is not recorded here |
| Contributor committing as `Pranav Varenya V` | 2 early commits on `main` | Initial repository setup |
| Claude Code agent, earlier sessions (Nov 9-10, committed as `yashdive` with Co-Authored-By) | OPT per-example recovery and paired analyses, GPU setup/pilots, `full_qwen05`, handoff ledgers | AI-assisted execution and reporting at the user's direction |
| Operator (the user) | Colab notebook runs, reconnects and relaunches; pushes as "Colab A100 run" (`3019621`, `3d0ad99`) | Ran `full_llama1` on their Colab L4 using the agent-written notebook |
| Claude Code agent, this session | This campaign folder, `research/campaign_report.py`, `WHOLE_PROJECT_REPORT.md`, handoff/matrix updates | AI-assisted benchmark execution, audits and reporting; no new scientific GPU result |

Source of each GPU result: OPT-1.3B/2.7B = teammate GPU runs (imported);
pilots and `full_qwen05` = RTX 3080 Ti runs launched by the agent on the user's host;
this session's benchmark = RTX 3080 Ti, agent-launched, guard-stopped;
`full_llama1` = Colab L4, operator-launched from the agent-written notebook.

Open question for the authors: who should be credited for the RTX 3080 Ti
runs (host owner vs. operator vs. agent assistance) in the paper.
