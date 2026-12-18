# Repository workflow

The `main` branch contains the MuJoCo line-following environment. The earlier
Pygame implementation was replaced on main in December 2026. Previous commits
remain in Git history.

Use a separate branch for each experiment. Record the source commit, simulation
changes, controller settings, and evaluation rules alongside your results.

Commit source, tests, examples, configurations, and selected research reports.
Keep raw runs, environments, videos, and downloaded papers outside ordinary Git
history. The local manuscript is maintained separately.

Protocol hashes depend on exact file bytes. Preserve `.gitattributes` when
reproducing an archived study. Publish matching code, configurations, and curated
data when releasing new research results.
