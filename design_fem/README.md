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

## Three-dimensional chamber cycles

The Fourier solid model retains the chamber outline, clamped inlet, free tip, material and follower pressure in the complete-chamber study. Each quadratic triangle sweeps around the axis. The radial and axial fields contain a mean plus cosine harmonics and the tangential field uses sine harmonics. The C++ kernel integrates the 3D compressible neo-Hookean stress and consistent tangent including the deformed pressure surface. Pressure is prescribed, with Newton equilibrium continued from 0 to 5 psi and back. The unloading branch starts at the peak and is solved independently at each decreasing pressure.

Run on macOS after installing the Python dependencies above. The arguments specify the meridian case, lobe count, modulation in mm, background mesh size in mm, angular quadrature count and pressure step in psi. Keep the numeric spellings below because the plotting script uses them in filenames. FFmpeg is needed for the movie.

```sh
out=../data/design_fem/solid
mkdir -p "$out"
clang++ -std=c++17 -O3 -dynamiclib harmonic.cpp -o "$out/harmonic.dylib"
clang++ -std=c++17 -O3 -dynamiclib -DORDER=2 harmonic.cpp -o "$out/harmonic2.dylib"
python check_solid.py
ORDER=2 python check_solid.py
for name in R5 four a14
do
    python solid.py "$name" 3 0 .95 3 .25
done
python solid.py one 3 0 .95 3 .125
python solid.py K 4 .55 .55 6 .25
SAVE_STATES=1 ORDER=2 python solid.py K 4 .55 .95 7 .25
ORDER=2 python stability.py
python show_solid.py K movie
```

K uses a 2.05 mm hub drop and an outward 1.33 mm arch. The additional vertical displacement is 0.55 sin²(πt) cos(4θ) mm with t spanning the diaphragm from radius 2.82 to 11 mm. It vanishes at both lands. Applying the same vertical shift to both faces preserves the axial thickness profile but varies the local normal thickness. The 0.72 mm starting wall reaches about 0.65 mm sampled separation. Verify fabrication limits before using this geometry.

The primary solve includes the mean and circumferential orders 4 and 8. The comparison uses the average shoulder travel. The linearity metric is the largest sampled deviation from the endpoint line divided by travel at 5 psi. The finer meridian mesh with only order 4 provides a sensitivity check. Solver files store pressure, mean travel, negative tangent pivot count, residual norm and first harmonic axial tip coefficient in rows. The CSV pairs loading and unloading at matched pressures.

The stability script uses the K loading states, the same mesh and projected tangents for coupled orders 1 and 3 and both reflection phases of 2 and 6. It reports pressure, mode selector and negative pivot count. The symmetry check and zero-threshold LU factorization with matching row and column permutations support the pivot test. These probes constrain transverse motion on the axis and omit other angular couplings. Stability results are local to sampled equilibria. The model cannot rule out separate branches, contact, dynamic instability or polymer hysteresis. A failed pressure step alone does not establish a fold.

## Combining four and eight lobes

Start with the K reference cycle and saved loading states above. Run from this directory on macOS with the same environment. The study uses the existing order-two library and a second build that accepts a vector of reference shape changes per node.

```sh
clang++ -std=c++17 -O3 -dynamiclib -DORDER=2 -DSHAPES harmonic.cpp -o ../data/design_fem/solid/shapes.dylib
ORDER=2 python lobes.py screen
ORDER=2 python lobes.py refine
ORDER=2 python lobes.py run
python compare_lobes.py
```

The extra displacement of each diaphragm face is a sum of nine terms in mm. Each term is sin²(πt) cos(jπt) cos(kθ), with j = 0, 1, 2 and k = 0, 4, 8. The model retains the K outline and pressure boundary. The optimizer estimates travel sensitivity by solving one adjoint system per pressure and differencing the residual at fixed displacement. It minimizes the largest estimated departure from the endpoint line subject to travel and sampled face separation constraints. A second pass updates sensitivities around opt0.07. Nonlinear pressure cycles evaluate the selected designs.

Double wave A is opt0.1 and B is ref0.035. Their nine coefficients are saved in the coeff arrays under ../data/design_fem/solid/lobes/. The separation constraint uses a discrete grid. The denser verification samples can fall slightly below the 0.649 mm target. The reported distances are estimates, not guaranteed wall thicknesses. The order-two solve omits higher angular harmonics that could couple to the eight-lobe pattern. Small differences in predicted travel need further verification.

## Opposed K diaphragms

After building the order-two kernel above, run the following from this directory.

```sh
ORDER=2 python pair_cycle.py
python pair_view.py
```

The pair occupies 18.196 mm at rest with a 16.373 mm outer radius. Two mirrored sealed hubs face a common pressurized cavity. A floating rigid interface at the center of the rim is the reference frame. The axial end spacing changes by twice the solved mean shoulder displacement. Both halves see equal gauge pressure with no external load. This symmetry allows one half to be solved and the second to be reflected and rotated. The plots show the lower hub fixed by a rigid translation. Pressure is prescribed directly. A supply port, manufacturing tolerances and compliance of the shared joint are outside this model.

The 0–45 degree sweep covers the distinct phases of a four-lobed reflection-symmetric shape in half-degree steps. The minimum height on each sampled pressure face gives a conservative separation bound for the sampled points by summing their distances from the midplane. A positive bound precludes overlap there, without needing a contact force model. The hub limits all angles equally. As a tie-breaker, maximize the smallest axial spacing at corresponding material stations of the wavy band, reference radii 5–9 mm. This secondary measure is distinct from nearest surface distance. Rotation does not affect travel under these boundary conditions.

The opposed folder under ../data/design_fem/ contains the FEM boundary states, pressure cycle CSV, phase sweep CSV, comparison plot and MP4. The movie interpolates quasi-static equilibria. Check clearances again for external loads or asymmetric deformation before fabrication.

## D20 direct chamber stack

D20 uses the 20 original 30° spiral stations from [the reference profile](fusion16/profile.py). The resting length is 268.29943 mm. The radii taper from 18.18067 to 6.72291 mm. The original spacing between consecutive rim centers decreases from 20.4632 to 7.5669 mm. This is the pitch of the arm, distinct from the shorter guide drum height. The arm axis in the exported models is +Z.

Each guide drum contains two opposed four-lobed faces with a 45° relative rotation. Six dry guide passages run through the perimeter at 60° intervals. The shared central pneumatic path starts at a 2.7 mm diameter inlet and closes inside the distal hub. The tendons need external end stops at the last rim and payout during extension. The model omits fittings, stops and base hardware. The hollow waist between each pair of drums is the intended bending region.

The faces use a nominal 0.74 mm thickness with a local slope correction. Wave depth reduces toward the tip to limit curvature. The earlier single-cell FEM used different dimensions and supports. Its predicted stroke does not transfer directly to this arm.

Run in design_fem with the Python environment described above. The render step also requires POV-Ray on PATH.

```sh
python direct_stack.py
python direct_check.py
python direct_render.py
python direct_layout.py
```

Generated files are in ../data/design_fem/direct/. SpiRob-D20.step is the continuous body. SpiRob-D20-routed.step adds six separate 0.78 mm reference cords. SpiRob-D20.stl contains the body only. The scripts check STEP readback, mesh topology and volume agreement, straight cable and bore clearance and the neighboring rim envelopes at an ideal 30° hinge. The bend view is an illustration. These checks do not establish printability, airtightness, usable loaded bend angle or simultaneous pressure and tendon performance.

## D20T tapered drums and transient stress maps

D20T places both ends of each drum on one conical envelope. It runs from radius 18.18067 mm at the proximal face of drum 1 to 6.72291 mm at the distal face of drum 20. The 2.537° half-angle leaves the gaps open for bending. The original D20 geometry remains available without the taper flag. The STEP and STL exports include all six guide passages. The routed STEP adds separate illustrative cords.

Use the project environment on macOS with Accelerate, clang++, FFmpeg and Arial. CAD files go under ../data/design_fem/direct/ and transient results under ../data/design_fem/d20t/. The optional CAD render needs POV-Ray.

```sh
python direct_stack.py --taper
python direct_check.py --taper
python direct_render.py --taper
out=../data/design_fem/d20t
mkdir -p "$out"
clang++ -std=c++17 -O3 -dynamiclib -framework Accelerate cycle/native.cpp -o "$out/native.dylib"
clang++ -std=c++17 -O3 -dynamiclib thermal.cpp -o "$out/thermal.dylib"
python pressure_transient.py .54 .0025
python pressure_transient.py .40 .00125
python bend_transient.py .54
python bend_transient.py .40
python tapered_results.py
python tapered_movie.py bend movie
python tapered_movie.py extend movie
```

The first numerical argument is the nominal background mesh spacing in mm. The second pressure argument is the maximum time step in seconds. Both studies use quadratic meridional elements, an angular average of the four-lobe diaphragm profiles, solid rims without guide holes, E = 20 MPa, Poisson ratio 0.47 and density 1200 kg/m³. The 3D cutaways reconstruct these reduced fields. They cannot resolve local stresses at guide holes, angular lobe interactions, friction, seal defects or anisotropic printing.

* **Bending.** The first circumferential harmonic of the linear elastic solid is statically condensed onto 20 relative rotations with inextensible station spacing. The dynamics integrate finite planar rotations, lumped mass and rotary inertia, with damping 12 M + 0.006 K in seconds-based units. One frictionless tendon ramps at 0.40 N/s. Stop at first rim-envelope contact or 30° at any joint. Check the recovered bending-plane boundaries for overlap. The local stress recovery is linear even at large gross rotation. This is a transient first-contact estimate, with no post-contact solution.
* **Extension.** A fixed inlet, free end and untensioned tendons isolate the pressure response. The axisymmetric compressible neo-Hookean solid uses follower pressure, consistent mass, damping 18 M + 0.0002 K and backward Euler integration. Uniform gauge pressure rises over 0.25 s to the previous 5 psi study ceiling, holds to 0.47 s and vents to zero by 0.72 s. The remaining time captures relaxation. The pressure ceiling and damping are modeling assumptions.
* **Stress.** Colors show element averages of von Mises stress at quadrature points. Bending uses cosine and sine harmonics for the angular recovery. The CSV records peak meridian element averages, not individual quadrature extrema. Displayed peaks are sensitive to mesh spacing and sharp root corners. Between the 0.54 and 0.40 mm runs, peak extension changed from 68.06 to 68.27 mm, bend at contact from 358.37° to 357.54° and maximum pressure-cycle element stress from 2.49 to 2.66 MPa. Do not use these peak values as validated material or hardware limits.

## D13 full arm with 30° flange stops

Use D13 for the unextended curl study. D20T has interference between turns. Its pressure and bend predictions do not transfer to D13.

```sh
python flange_stack.py
python flange_check.py
python flange_view.py
python flange_board.py
```

The first two commands write the body STEP and STL, routed STEP, station dimensions, stop checks and nonadjacent clearances under ../data/design_fem/direct/SpiRob-D13*. The renders require POV-Ray. See ../data/design_fem/d13/overview.png for the full design.

D13 retains the 268.30 mm length and the original end radii, inlet and six tapering guides. Thirteen chambers each have two opposing four-lobed diaphragms. The 12 joints span one full turn at the stops. Each successive pivot interval is 90% of the preceding one, giving a discrete logarithmic spiral at equal angles. The diameter follows a single straight taper between the end faces. Chamber walls occupy 72.3% of the resting length, up from 40.0% on D20T. The remaining gaps allow bending.

Each neighboring pair has flat faces at equal distance d from the neck pivot. For the smaller face radius R, d = R tan(15°). The smaller inside corner contacts the larger annulus exactly at 30°. The stop check uses the guide opening nearest that point and bounds the opposed folded surfaces over all azimuths. It excludes the shared flexible neck. Minimum radial distance from the stop to the larger face's guide opening is 0.755 mm. The nominal membrane clearance bound against the opposite membrane or rim is 0.797 mm.

For non-neighbors, flange_check.py encloses each chamber in a pivot-to-pivot frustum. It tests planar, same-direction bends with each joint independently between 0° and 30°. A dynamic program bounds the projected gap for each pair, allowing a different separating axis for each terminal heading. The 0.5° absolute heading grid includes an angular rounding allowance. The smallest lower bound is 3.83 mm between chambers 11 and 13.

These are rigid geometric limits at zero extension. The curl view rounds the necks for display and connects tendon centers between guides. It omits contact mechanics, neck deformation under load, cord friction, tendon anchors, tolerances and stop compression. The model does not establish achievable curl under tension, pressure stroke or clearance in a spatial or reversing bend.

## D13C conical flange interfaces

D13C keeps the D13 pivot positions and full-arm taper. Each facing rim has a conical stop inclined 15° from a transverse plane, with a tangent 0.35 mm radius blend into the outer wall. A short flat shoulder supports the membrane inside the tendon holes. The shoulders move closer together. The arch and lobe amplitudes in the two largest chambers use 90% of the usual span-based values to clear the stops.

```sh
python cone_stack.py
python cone_check.py
python flange_view.py --cone
python cone_board.py
```

The body STEP, routed STEP, body STL and stop CSV use ../data/design_fem/direct/SpiRob-D13C* and the static views use ../data/design_fem/d13c/. The original D13 commands still generate the flat version.

At radius r each cone is r tan(15°) from its pivot. At 30° the inside generators coincide. At the guide azimuth the portion outside both openings measures 1.54 mm on the first joint and 0.51 mm on the last. This is nominal line contact. The cross-section check compares the overlap of the two openings with a reference cord at the pivot guide radius. The rigid model does not predict contact pressure, tendon friction, pinch under load or manufacturing errors. The smallest conservative fold clearance to the joint bisector is 0.099 mm. Check the tolerance stack and neck compliance before fabrication.

## S13 asymmetric stops from the curled spiral

S13 starts with a logarithmic spiral in the plane of the bend. It keeps the reference radii of 18.18067 and 6.72291 mm, the 268.29943 mm resting length, six guide paths and 13 chambers. Each chamber has two four-lobed diaphragms at a 45° phase offset.

```sh
python spiral_stack.py
python spiral_check.py
python flange_view.py --spiral
python spiral_board.py
```

Read the straight body STEP, STL and stop measurements under ../data/design_fem/direct/SpiRob-S13*. The rendered straight and curled views, section, overview and spiral construction are in ../data/design_fem/s13/. Rendering uses POV-Ray. The optional `python spiral_stack.py --routed` exports a separate reference STEP with cord solids for inspection only.

1. Put 13 consecutive chords at 30° angular intervals. Set the scale ratio to (6.72291 / 18.18067)^(1/12) = 0.92044028. Both chord lengths and the distances of the chord midpoints from the pole shrink by that factor. Assign taper radii in the same ratio at those midpoints.
2. Cut the first and last chords at their midpoints for flat ends. Scale the remaining path to fit between the end faces, reserving 2.50 and 1.25 mm for the two end hubs. This choice leaves one full turn of heading change at the 12 joints. It uses the previous length to set the scale and leaves a gap between turns.
3. At each pivot, project the ray toward the spiral pole into both local chord frames. The two stop angles from the transverse planes are 6.211° at the tip end of the preceding chamber and 23.789° at the base end of the following chamber. Unfold by accumulating chord lengths. Revolve the two inclined stop profiles about the straight axis, blend the outside edges at 0.35 mm radius and recess the shallow-side membrane mounts to clear the folds.
4. Reconstruct the pivot positions from the straight lengths and rotations, check coincident rays and sample the STEP across each expected contact line. At a tendon guide the continuous outer contact line ranges from 0.927 mm down to 0.212 mm. The common bore interval is measured along the ray. The CSV allowance subtracts the nominal cord radius from half this interval.

The nonadjacent envelope check gives a 4.46 mm lower bound for independent planar same-direction bends from 0° to 30° at zero extension. The views show prescribed rigid rotations and illustrative necks and cords. The narrow tip stop, tendon travel, loaded neck behavior and tolerances need physical or mechanical verification.

## S13 in Autodesk Fusion

Run `python s13_fusion.py` from design_fem to generate S13-core.step and S13.py under ../data/design_fem/s13/. Run that generated Python script inside Fusion on the same machine. It opens a new design and writes local archives. The generated file embeds the absolute output path and the computed meridians. Regenerate it after moving the checkout. The s13_native.py file is the template.

SpiRob-S13.f3d contains one body. The imported base preserves the four-lobed membranes, their shoulders, flexible necks and pneumatic passage. Each outer rim has its own editable meridian sketch and joined revolve. The first bore is a loft with a sixfold pattern. BaseGuideDiameter and TipGuideDiameter control the diameters on the 0 and 270 mm reference planes. The optional `python s13_fusion.py --routed` also generates a script that exports SpiRob-S13-routed.f3d for inspection only. That file adds six separate reference solids with a shared CordDiameter. The two axial section analyses and the Full curl reference sketch are initially hidden. The sketch is a static layout, independent of the solid history.

Use the Python geometry source to change the spiral or membranes and regenerate the design. The native script checks the stock S13 volume against the independent STEP and checks feature health before export. Update that regression value only after verifying a new design. The blue and gold finishes are visual aids. They do not specify physical material properties.

## H20 hollowed original SpiRob

H20 is a separate study of the original 20-link SpiRob profile in [fusion16/profile.py](fusion16/profile.py). It retains the 268.30 mm length, stepped rims, asymmetric cones, narrow necks and six straight tendon routes. It uses the S13P allowance of 0.14 mm radially on the guide cutters. The prototype ends at the fourth pivot and includes the same 9 mm push-on hose barb. Both models are single solids with empty guides.

The generator revolves the original blank, cuts six guide paths and removes two annular pockets from every link. A third cut between each pair leaves two four-lobed membranes with a 45° relative rotation. The axial bore connects all cavities and stops in the final chamber. Small flat lands join the pocket walls to the spline faces. The target membrane thickness is 1.14 mm. Free span falls from 8.00 to 1.32 mm, and the original neck entering link 20 has only 0.75 mm of radial wall around the airway. Check the tip separately for sealing and useful travel.

```sh
python hollow20.py --first-four
python hollow20.py
python hollow_check.py
python hollow_view.py
python hollow20.py --first-four --plate
python hollow20.py --first-four --slice
python hollow20.py --first-four --audit
python hollow20.py --plate
python hollow20.py --slice
python hollow20.py --audit
```

The STEP and STL outputs use ../data/design_fem/direct/SpiRob-H20*. Sections, clearance checks and per-link measurements are in ../data/design_fem/hollow20/. Open the 3MF in first-four-hose/ or arm/ as a QIDI project for the painted support regions. The same toolpath checks and physical limitations described below for S13P apply.

The original 30° joint stops do not guarantee clearance across the whole spiral. In the equal-angle planar sweep, nonadjacent rigid drum envelopes start overlapping near 24.05°. At 30° a longitudinal section taken from the hollowed STL shows material overlap for eight nonadjacent pairs. The check excludes neck mechanics and pressure deformation. These results do not predict the actuation curve or the physical contact angle.

### H20 with the original base mount

Export the complete Fusion designs `Spirob_thinner_backbone` and `Base_holder` to STEP in ../data/design_fem/hollow20/mount/ under those names. Use the same versions as the reference exports. The generator identifies the original 55.5 mm diameter, 9 mm thick Body49 and the holder plate by their volumes. It preserves the three locking tabs and blind holes, aligns the six bores with the tapered H20 guides and joins the existing inlet through the mount. The 9 mm hose barb sits on the exposed face at axial position −10.5 mm. Both H20 STEP files from the preceding section are required.

```sh
python h20_mount.py --first-four
python h20_mount.py
python h20_mount.py --first-four --plate
python h20_mount.py --first-four --slice
python h20_mount.py --first-four --audit
```

Use the mounted STEP and STL files under ../data/design_fem/direct/SpiRob-H20*mount.*. The generated Fusion scripts in ../data/design_fem/hollow20/mount/ open separate designs and add the barb as a joined revolve. The four-link QIDI project is under mount/first-four/. Its support painting includes the underside of the mounting tabs.

The unmodified holder covers the air inlet. Base_holder-hose-clearance.step adds a 9 mm center opening through its 1.2 mm back wall. The prototype check seats the mount against that wall and tests for solid interference with the revised holder. Check insertion, locking, tube fit and air sealing on the physical parts.

## S13P with a full first link

Use **S13P-full** for the current standard arm and four-chamber prototype. From the inlet face to the first pivot, link 1 takes the full spiral chord of 34.780787 mm. The first twelve link lengths follow `L[i] = L[1] × (tip_radius / base_radius)^((i−1)/12)` with one-based indexing. The existing terminal cut and seal are unchanged. For the actual end coordinates use `lengths.csv`. The full arm spans 283.189824 mm. The four-link sample spans 123.383350 mm plus the 9 mm hose barb.

The outer radii remain 18.18067 and 6.72291 mm. The taper half-angle is now 2.348°. The straight guide and air passage profiles span the longer arm with the same endpoint dimensions. The two stop faces still sum to 30°. The smallest uninterrupted contact outside a guide is only 0.055 mm at the last joint. Check the printed stop and guide clearance before relying on the nominal curl. The CAD checks assume unloaded links with planar hinge rotation.

Run in design_fem. Keep `--full-base` on each command so geometry, support painting and toolpath checks use the same dimensions.

```sh
python s13_print.py --full-base
python s13_print.py --full-base --first-four
python s13_hose.py --full-base
python s13_hose.py --full-base --plate
python s13_hose.py --full-base --slice
python s13_hose.py --full-base --audit
python s13_plate.py arm --full-base
python s13_plate.py arm --full-base --slice
python s13_audit.py arm --full-base
python s13_fusion.py --full-base
python s13_hose.py --full-base --fusion
```

STEP and STL files are under ../data/design_fem/direct/SpiRob-S13P-full*. The QIDI projects are in ../data/design_fem/s13p-full/arm/ and ../data/design_fem/s13p-full/first-four-hose/. Open the 3MF as a project to preserve support painting. The last two commands prepare S13P-full.py and first-four-hose/Prototype.py inside ../data/design_fem/s13p-full/ for execution in Fusion. The hose fitting is on the four-link sample only. The earlier short-base geometry and its files remain available with the commands below.

## Earlier S13P-open for the QIDI Q1 Pro

Use the `SpiRob-S13P-open` files. The older S13P plates allowed support edges inside the nominal guide envelope. S13P-open retains the S13 envelope, 30° stops and six cord paths. The only body is the arm. Install the tendons after printing. Each diaphragm targets 1.14 mm through the curved wall, equivalent to three nominal 0.38 mm tracks. The sampled minimum is 1.127 mm. The guide-to-chamber ligament and neck wall target at least 1.18 mm radially. This reduces the flexible span and wave height, especially near the tip. Expect a change in stiffness and pressure response. Earlier strain curves do not validate S13P.

Open the 3MF as a **project** in QIDI Studio. Keep manual support painting enabled. The paint selects underside faces in a strip between the lowest guides. There are no modifier solids. The STEP and STL omit support settings. Changing support generation or orientation requires a fresh check. The 268.30 mm arm lies diagonally on its side, pitched along the taper and rolled 30° to keep supports clear of the cords. The project uses a 0.4 mm nozzle, Generic TPU 95A, 0.20 mm first layer, 0.12 mm subsequent layers, Arachne walls, three loops, zero seam gap, 100% infill, a 5 mm outer brim and build-plate supports. Track count varies around folds. Match flow and temperature to the actual spool and inspect the new slice after changing settings.

The body files are under ../data/design_fem/direct/SpiRob-S13P-open*. The local QIDI projects, audit tables and sections are under ../data/design_fem/s13p-open/q1/. Use the tip sample first to check the tightest passages and support removal. Its inlet is 1.505 mm in diameter. The base sample has the full arm's 2.70 mm inlet and largest roof spans. Both reproduce two chambers, four membranes, one joint and a sealed end. The longer `--first-four` sample preserves chambers 1–4, eight membranes and three joints, with a sealed hub after the fourth chamber. Check all six routes with the 0.78 mm cord. Compare pressure decay against the capped supply alone after settling, inspect the fitting, neck, seams and guides for leakage, and repeat after flexing. A passed sample still requires a full-arm leak check. There is no pressure rating.

To rebuild locally on macOS, use the Python environment above, clang++ and QIDI Studio 02.07.02.73. Plate generation reads the archived profile from ../data/design_fem/original/cycle/Ta/disk/R5KS/SpiRob-L1-L3-KS.3mf. Generated data and this archive stay outside Git. Run the following from design_fem.

```sh
python s13_print.py
python s13_print.py --coupon
python s13_print.py --first-four
python s13_print.py --tip
python s13_fusion.py --print
python s13_plate.py q1/arm
python s13_plate.py q1/coupon --coupon
python s13_plate.py q1/first-four --first-four
python s13_plate.py q1/tip --tip
python s13_plate.py q1/arm --slice
python s13_plate.py q1/coupon --coupon --slice
python s13_plate.py q1/first-four --first-four --slice
python s13_plate.py q1/tip --tip --slice
python s13_audit.py q1/arm
python s13_audit.py q1/coupon --coupon
python s13_audit.py q1/first-four --first-four
python s13_audit.py q1/tip --tip
python s13_sections.py
```

The optional Fusion preparation writes S13P-open.py and S13P-open-core.step into ../data/design_fem/s13p-open/. Run the generated script in Fusion for a body-only archive. The QIDI workflow uses the independent STEP and mesh.

The audit expects the original plate transform, relative extrusion and linear QIDI paths. It samples variable-width tracks on a 0.05 mm XY grid with one slab per layer. It checks nominal layer islands for any overlap with the prior layer or nearby support and checks the entire original tapered guide diameter for all six paths through and between drums. The clearance bound includes track width and layer height for the arm, support and brim. The CAD cutter adds 0.14 mm radially to accommodate bead edges. Chamber radii decrease by the same amount to preserve the sealing wall. At the last stop the nominal contact length outside a guide drops to 0.062 mm. Verify contact on a physical sample before relying on the stop. A virtual disk closes only the inlet. Face-connected air must reach every chamber without reaching the exterior, encountering support or losing the axial passage. The flood repeats at 95% track width. These geometric tests cannot resolve smaller pores, poor interlayer bonding, bridging sag, fused supports or fatigue. Do not use the width sensitivity test as a flow calibration.

## S13P four-chamber prototype with hose barb

Use the standard S13P-open first four chambers for this prototype. The integral fitting reproduces the outside of the earlier SpiRob pressure connector. It projects 9 mm from the base, with 7 mm from the tip to the hose stop, a 3.00 mm stem and a rounded 4.52 mm retaining lip. Its 1.50 mm bore flares into the 2.70 mm inlet. The hose inside diameter is unconfirmed. Check fit with the actual tubing. Leave all six tendon guides empty during printing.

Start with the STEP from `python s13_print.py --first-four`. Run the commands below from design_fem.

```sh
python s13_hose.py
python s13_hose.py --plate
python s13_hose.py --slice
python s13_hose.py --audit
python s13_hose.py --fusion
```

The STEP and STL are under ../data/design_fem/direct/SpiRob-S13P-open-1-4-hose.*. The QIDI project and checks are under ../data/design_fem/s13p-open/first-four-hose/. Open the 3MF as a project to retain support painting. The air check places its virtual seal 0.72 mm inside the barb and tests for axial obstruction from the mouth. Check the printed bore after support removal and test hose retention and leakage before and after flexing. The optional last command prepares Prototype.py in the same directory for execution in Fusion. It imports the four-chamber STEP into a new document and joins the barb as an editable revolve.

## S13P slim with recessed cylinders

This alternative keeps the S13P-open chamber interiors, diaphragm profiles, air circuit, overall length and 30° stops. A rounded revolved cut leaves a 1.18 mm cylindrical wall between the guide rings of each of the first 12 drums. The last drum has just 3.16 mm of outer band and stays intact. The six cords would run exposed across the recesses. Check for rubbing and pressure-induced expansion before relying on the clearance. The curled reference sketch in Fusion traces the original outer envelope. All geometry and slice checks are unloaded.

Start with the full and first-four S13P-open STEP files generated above. Run these commands in design_fem. The section comparison also uses the early D20 STL. The optional Fusion command prepares S13P-slim.py for execution in Fusion and checks the rebuilt volume against the independent CAD model during export.

```sh
python s13_slim.py
python s13_slim.py --first-four
python s13_slim.py --plate
python s13_slim.py --slice
python s13_slim.py --audit
python s13_slim.py --first-four --plate
python s13_slim.py --first-four --slice
python s13_slim.py --first-four --audit
python s13_fusion.py --slim
python slim_compare.py
```

The solids and meshes are under ../data/design_fem/direct/SpiRob-S13P-slim*. The separate Fusion, comparison and QIDI outputs are under ../data/design_fem/s13p-slim/. Open the 3MF as a project to keep the manual support painting. Repeat the guide and air checks if the slicer settings change.
