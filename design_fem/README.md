# Design FEM

[Numeric rigid-link simulation](../numeric-rigidlink/README.md) models arm motion. This project estimates the deformation of the pneumatic links themselves.

## Single diaphragm

Run in this directory using Python 3.12.12 and the packages in requirements.txt.

```sh
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python membrane.py 48 3
python membrane.py 80 5 Flat R5 Trough T14 T16 T17
python membrane.py 112 7 R5 Trough T16
python plot_membrane.py
```

The arguments give the number of radial intervals, thickness layers and optional case names. Results go to ../data/design_fem/membrane/. The plot uses the 80 by 5 mesh. The CSV files hold one-link displacement, gauge pressure and peak principal engineering strain. The interpolated five_links.csv reports millimeters.

The middle R5 diaphragm spans radii 2.6 to 11.175 mm. The R5 centerline rises 1 mm from hub to rim. Trough adds a single inward cosine groove of depth 1.5 mm relative to this slope, with zero added slope at both ends. T16 increases this to 1.6 mm. Both surfaces follow normal offsets of 0.36 mm. The waves add material. This comparison holds thickness constant.

The inherited compressible neo-Hookean model uses E = 20 MPa and Poisson ratio 0.47. Quadratic axisymmetric triangles carry follower pressure on the underside plus a closed-end thrust. The outer rim is fixed and the rigid hub translates axially. Displacement continuation solves for pressure at 0.2 mm increments. The five-link estimate multiplies free travel by five at equal pressure. It omits taper, fillets, housing compliance, contact, damping and external loads.

At 4 mm per link, R5 and Trough require 18.89 and 4.05 psi respectively (18.86 and 4.04 on the finer mesh). The 1.6 mm groove needs 3.68 psi but approaches a pressure plateau. At 1.7 mm the curve reverses locally. Prefer the 1.5 mm candidate for further testing. A rising sampled curve does not establish stability. Peak strains near rigid clamps remain mesh sensitive.

At 20 psi the simplified R5 gives 20.37 mm versus 24.42 mm in the earlier dynamic five-link loading run. Use the curves for screening. Validate with the full geometry before predicting actuator performance.

## Original study

The original scripts are organized as in the Fusion MCP workspace. Run the older R5 driver from cycle/ as r5/run.py. It depends on folds/, fusion16/, cycle/barb/ and the native library built by cycle/build.sh on macOS. Some legacy scripts require local Fusion, slicer installations, absolute paths or prior results. The new diaphragm study requires none of those. The shared solver now starts pressure traversal at a boundary endpoint so an interior trough can be the lowest point.

The local snapshot at ../data/design_fem/original/ includes the source, CAD, meshes and recorded outputs together, excluding the Python environment and bytecode caches. It is outside Git. Keep new generated data under ../data/design_fem/.

## Complete single chamber

Use this model to compare chamber profiles. The earlier membrane study isolates the diaphragm between rigid supports.

```sh
python chamber.py .85 .25
python chamber.py .55 .125 R5 four one a14 arch pair2
python chamber_movie.py
```

The arguments specify background mesh size and axial displacement increment in mm. The diaphragm uses finer local spacing. Files under ../data/design_fem/chamber/ include the meridian boundary at each equilibrium, pressure and travel, the interpolated comparison CSV, a PNG and a video. Rendering needs FFmpeg on PATH.

The section approximates the middle R5 body with straight wall segments, a sealed distal end, an open supply port and a fixed annular base. The axis has zero radial displacement. The inherited axisymmetric solid formulation includes hoop stretch and integrates pressure normal to the deformed cavity from inlet to cap. Travel is the displacement at the outer edge of the top shoulder. The movie mirrors the section about its rotation axis and interpolates quasi-static equilibria. A dashed horizontal line marks the resting shoulder.

Case parameters are wave count, inward depth and hub drop in mm. Negative depth forms an outward arch. The 0.72 mm membrane uses normal offsets over an 8.18 mm corrugated span. Depth varies with count to avoid offset cusps. Tests compare feasible combinations of these parameters, without controlling for material volume. The a14 arch rises 1.4 mm above a slope with 1.5 mm hub drop. From 0 to 5 psi its maximum departure from the straight line between endpoints is about 5.4% of final travel. Exclude nonmonotone paths from pressure interpolation. The screen does not model contact, polymer hysteresis, print anisotropy or non-axisymmetric buckling.
