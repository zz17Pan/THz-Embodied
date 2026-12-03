# Native visibility with Habitat-Sim

The pinned environment uses Habitat-Sim 0.3.3, Python 3.9 and NumPy 1.26.4 on headless Linux x86-64. From the source distribution, create the environment and run the geometry checks.

```sh
conda create -n thz-native --file environments/habitat-linux-64.explicit.txt
conda activate thz-native
python -m pip install -r environments/habitat-runtime-py39.txt
python -m pip install .
thz-embodied habitat-preflight
mkdir -p results
python validation/pair_physics.py --backend analytic --report results/analytic-pair.json
python validation/pair_physics.py --backend habitat --report results/native-pair.json
python validation/figure2_native.py --report results/native-figure2.json
```

Set `"backend":"habitat"` in a recipe to select Habitat-Sim. The CPU examples use the analytic geometry backend by default.

The adapter reads back the transforms of the procedural boxes. Bullet casts each element-pair segment against a subdivided box mesh in the box’s local coordinates. The report counts physical segments and triangle queries separately. A metre-scale floor supports navigation queries. Both backends expose the same world coordinates in metres, with z pointing up.

The checks compare the first object hit, the binary visibility mask and the distance-weighted retained energy with analytic box geometry and an independent intersection against the six box faces.
