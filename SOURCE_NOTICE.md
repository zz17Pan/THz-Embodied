# Sources and attribution

Zhi Zeng developed THz-Embodied. Its array geometry, spherical-wave channel, pilot allocation, sensor timing and statistical channel routines build on the author’s earlier THz simulation code. The forklift, pallet, cargo and shelving are procedural models.

The base recipe embeds `synthetic_LOS.conf`, which specifies path-loss coefficients, cluster count, delay spread and angular spreads. Each statistical archive records the source filename and SHA-256 digest alongside the frequencies and link distances sampled during the run.

Recipe 90011 defines the motion and loads in Figure 2 of the accompanying paper. The bundled visibility matrices give the results for the pallet-only and loaded trajectories on the recipe’s 20 ms grid.

Zhi Zeng licenses the code, documentation, geometry, examples, synthetic parameters, Figure 2 recipe and reference arrays. [License](LICENSE) · [Suggested paper citation](CITATION.md)

The separately distributed group THz generator v1.5 and its copy of QuaDRiGa have their own non-commercial terms. External engines and independently supplied measurements are governed by their respective licenses.
