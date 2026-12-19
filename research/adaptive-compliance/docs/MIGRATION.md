# Migration record

Source inventory started at 254105a. This was a static migration. No project program, simulation, test suite, LaTeX build or hardware session was run. Preserve the originals until regenerated artifacts pass review.

| Origin | Project copy and changes |
|---|---|
| Legacy spike-learning directory | Numerical source and notes in the numerical project. Tables, trajectory probes, graphics and movies in simulation/reference. The old study is retained as a snapshot. Its obsolete build paths are superseded. |
| Old numerical alias | The former local symlink was replaced with a real directory. The body, renderer, headers, controller and plant wrapper now live together in plant/. Geometry is a private copy. |
| Earlier research stack | The experiment, support and test modules were copied into this project. The unrelated case-12 calibration command was removed. The native force API adapter follows the successful historical session. The provider client files and model inputs are private. |
| Early server results | Selected raw trial folders, predictor fitting, circuit replay and comparison scripts are preserved. The protocol name physical20 describes the plan. Only 13 laps were measured. |
| loihi-closer15-NYay10CO and loihi-med4-5bPDr5A7 | Project copies in experiments/closer and experiments/series15 preserve partial trials, board traces and acquisition scripts. The 15-lap analysis and movie now read project paths and write to working/. |
| Paper | An independent review draft with copies of existing figures and the conference class. The original paper text is excluded. |

Use [the manifest](../../../data/adaptive-compliance/manifest.csv) for membership. Source hashes in the private provenance folder describe pre-migration files. They are for auditing provenance only. No working command needs the originals. The data checksum inventory covers copied evidence, including archived scripts, which can retain obsolete paths.

The historical 15-lap loader read source from Git revision b790ec2 and two Pi-only files. The copied progress_circle module matched its recorded hash before pruning. The available progress_pi variant differs. The adaptive path passes its own trial callback to marker tracking. Exact live equivalence has not been established. The historical launchers and controller checksums are preserved for comparison. The last block used a lower receiver scheduling priority after a feedback overrun.

The data snapshot, manuscript and provider files are private and must be restored separately on another machine. The shared root pins.json and installation of control_core are required only for hardware. No secrets were migrated. Use the offline Makefile targets before considering a fresh hardware run.
