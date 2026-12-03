# Scientific checks

Install the package before running the scripts. The commands below assume the source distribution is available in the current directory and use fresh output paths.

```sh
python -m pytest -q tests
python validation/public_equivalence.py --root pair-check --report equivalence.json
python validation/straight_task.py --interface python --out straight-check
python validation/straight_task.py --interface cli --out cli-check
```

The straight check regenerates complete 512-tone data for 1,223, 1,181 and 591 frames and checks the aligned six-dimensional receiver motion. A 16-tone coarse-grid physical control tests individual interventions in a full RF archive. It checks common random draws, source payloads, actual arrival bins, per-tone power, channel samples and cargo first hits. Separate feature and full-archive paths are compared on a small episode.

For the paper, `thz-embodied figure2 --out fig2` compares two complete visibility matrices with the packaged reference matrices and the 64 snapshot values in the recipe. The installed command can also draw directly from those matrices. The native geometry checks compare first-hit objects and the RF response to controlled obstacles. [Native checks](HABITAT.md)

