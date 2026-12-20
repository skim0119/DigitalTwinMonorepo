"""Fusion script template. Run s13_fusion.py to embed the S13 meridians."""

import adsk.core as C
import adsk.fusion as F

SPEC = None
DEFAULT_DIR = None

P = C.Point3D.create
V = C.ValueInput.createByString
OP = F.FeatureOperations


def verify(feature, title):
    feature.name = title
    assert feature.healthState == F.FeatureHealthStates.HealthyFeatureHealthState, (
        title,
        feature.errorOrWarningMessage,
    )
    return feature


def meridian(root, i, row, cut=False):
    sk = root.sketches.add(root.xZConstructionPlane)
    sk.name = (
        f"Waist {i:02} | rounded transitions"
        if cut
        else f"Rim {i:02} | cone faces and tangent blends"
    )

    def point(zr):
        z, r = zr
        return sk.modelToSketchSpace(P(r / 10, 0, z / 10))

    pts = list(map(point, row["points"]))
    sk.isComputeDeferred = True
    j = 0
    while j < len(pts) - 1:
        if j in row["arcs"]:
            sk.sketchCurves.sketchArcs.addByThreePoints(*pts[j : j + 3])
            j += 2
        else:
            sk.sketchCurves.sketchLines.addByTwoPoints(pts[j], pts[j + 1])
            j += 1
    sk.isComputeDeferred = False
    assert sk.profiles.count == 1, (i, sk.profiles.count)
    features = root.features.revolveFeatures
    spec = features.createInput(
        sk.profiles.item(0),
        root.zConstructionAxis,
        OP.CutFeatureOperation if cut else OP.JoinFeatureOperation,
    )
    spec.setAngleExtent(False, V("360 deg"))
    verify(
        features.add(spec),
        f"Recess {i:02} | split guide rings"
        if cut
        else f"Chamber {i:02} | tapered rim and stop",
    )
    sk.isLightBulbOn = False


def guides(d, r):
    planes = [r.xYConstructionPlane]
    plane_input = r.constructionPlanes.createInput()
    plane_input.setByOffset(planes[0], V(f"{SPEC['stations'][1]} mm"))
    plane = r.constructionPlanes.add(plane_input)
    plane.name = "Tendon taper end"
    plane.isLightBulbOn = False
    planes.append(plane)
    lofts = r.features.loftFeatures
    spec = lofts.createInput(OP.CutFeatureOperation)
    for i, pl in enumerate(planes):
        tag = ("Base", "Tip")[i]
        sk = r.sketches.add(pl)
        sk.name = tag + " guide position and diameter"
        x = SPEC["offsets"][i] / 10
        radius = SPEC["radii"][i] / 10
        circle = sk.sketchCurves.sketchCircles.addByCenterRadius(P(x, 0, 0), radius)
        circle.centerSketchPoint.isFixed = True
        name = tag + "GuideDiameter"
        d.userParameters.add(
            name,
            V(f"{radius * 20} mm"),
            "mm",
            tag + " tendon hole at taper reference plane",
        )
        dim = sk.sketchDimensions.addDiameterDimension(circle, P(x + 0.32, 0.36, 0))
        dim.parameter.expression = name
        spec.loftSections.add(sk.profiles.item(0))
        sk.isLightBulbOn = False
    spec.isSolid = True
    cut = verify(lofts.add(spec), "Tapered tendon bore")
    objects = C.ObjectCollection.create()
    objects.add(cut)
    patterns = r.features.circularPatternFeatures
    spec = patterns.createInput(objects, r.zConstructionAxis)
    spec.quantity = V("6")
    spec.totalAngle = V("360 deg")
    spec.isSymmetric = False
    verify(patterns.add(spec), "Six guides at 60 degrees")


def run(context):
    app = C.Application.get()
    im = app.importManager
    doc = im.importToNewDocument(
        im.createSTEPImportOptions(DEFAULT_DIR + "/S13-core.step")
    )
    doc.name = "SpiRob S13 - spiral chamber arm"
    d = F.Design.cast(doc.products.itemByProductType("DesignProductType"))
    d.designType = F.DesignTypes.ParametricDesignType
    r = d.rootComponent
    assert r.bRepBodies.count == 1 and r.bRepBodies.item(0).isSolid
    r.bRepBodies.item(0).name = "S13 | 26 diaphragms and air path"
    print("Core volume", r.bRepBodies.item(0).volume)
    for i, row in enumerate(SPEC["rims"], 1):
        meridian(r, i, row)
    print("Rims", r.bRepBodies.item(0).volume)
    guides(d, r)
    for i, row in enumerate(SPEC.get("waists", []), 1):
        meridian(r, i, row, cut=True)
    d.computeAll()
    b = r.bRepBodies.item(0)
    print(
        "Finished", doc.name, d.timeline.count, b.lumps.count, b.volume, b.faces.count
    )
    assert (
        b.isSolid
        and b.lumps.count == 1
        and abs(
            b.getPhysicalProperties(
                F.CalculationAccuracy.VeryHighCalculationAccuracy
            ).volume
            - SPEC["volume"]
        )
        < 0.005
    )
    finish(app, d)
    if SPEC["routed"]:
        tendons(app, d)


def tint(app, d, name, rgb):
    lib = app.materialLibraries.itemByName("Fusion Appearance Library")
    paint = d.appearances.addByCopy(
        lib.appearances.itemByName("Plastic - Matte (Blue)"), name
    )
    paint.appearanceProperties.itemById("opaque_albedo").value = C.Color.create(
        *rgb, 255
    )
    return paint


def references(d, r):
    sk = r.sketches.add(r.xZConstructionPlane)
    sk.name = "Full curl | 12 turns of 30 deg | show for reference"
    sk.isComputeDeferred = True

    def point(zr):
        return sk.modelToSketchSpace(P((zr[1] + 47) / 10, 0, (zr[0] + 110) / 10))

    for a, b in SPEC["reference"]:
        sk.sketchCurves.sketchLines.addByTwoPoints(
            point(a), point(b)
        ).isConstruction = True
    sk.isComputeDeferred = False
    sk.isLightBulbOn = False
    sections = d.analyses.sectionAnalyses
    for plane, name in [
        (r.xZConstructionPlane, "Axial | paired membranes and opposing tendon bores"),
        (r.yZConstructionPlane, "Axial | central passage and sealed tip"),
    ]:
        spec = sections.createInput(plane, 0.0)
        spec.isHatchShown = False
        sec = sections.add(spec)
        sec.name = name
        sec.isLightBulbOn = False


def camera(app):
    view = app.activeViewport
    cam = view.camera
    cam.cameraType = C.CameraTypes.OrthographicCameraType
    cam.eye = P(3.6, 58, 0)
    if "waists" in SPEC:
        cam.eye = P(20, 48, -19)
    cam.target = P(0, 0, SPEC["length"] / 20)
    cam.upVector = C.Vector3D.create(1, 0, 0)
    if "waists" in SPEC:
        cam.upVector = C.Vector3D.create(0.92, -0.38, 0.14)
    cam.isSmoothTransition = False
    cam.isFitView = True
    view.camera = cam
    view.refresh()
    return view


def archive(app, d, tag):
    r = d.rootComponent
    d.computeAll()
    assert all(
        t.entity.healthState == F.FeatureHealthStates.HealthyFeatureHealthState
        for t in d.timeline
        if hasattr(t.entity, "healthState")
    )
    path = DEFAULT_DIR + "/SpiRob-S13" + tag
    view = camera(app)
    exp = d.exportManager
    assert exp.execute(exp.createFusionArchiveExportOptions(path + ".f3d"))
    if "waists" in SPEC:
        opt = C.SaveImageFileOptions.create(path + ".png")
        opt.width, opt.height = 2100, 710
        opt.isAntiAliased = True
        opt.isBackgroundTransparent = True
        assert view.saveAsImageFileWithOptions(opt)
    else:
        assert view.saveAsImageFile(path + ".png", 1800, 680)
    print("Archive", tag, r.bRepBodies.count, d.timeline.count)


def finish(app, d):
    r = d.rootComponent
    assert app.activeDocument.name.startswith("SpiRob S13") and r.bRepBodies.count == 1
    b = r.bRepBodies.item(0)
    b.name = "S13 | Single-piece pneumatic arm"
    b.appearance = tint(
        app, d, "S13 ocean blue", (122, 198, 231) if "waists" in SPEC else (35, 92, 133)
    )
    references(d, r)
    archive(app, d, "")
    exp = d.exportManager
    assert exp.execute(
        exp.createSTEPExportOptions(DEFAULT_DIR + "/SpiRob-S13-fusion.step")
    )


def tendons(app, d):
    r = d.rootComponent
    assert app.activeDocument.name.startswith("SpiRob S13") and r.bRepBodies.count == 1
    arm = r.bRepBodies.item(0)
    d.userParameters.add(
        "CordDiameter", V("0.78 mm"), "mm", "Reference tendon, shown in gold"
    )
    lofts = r.features.loftFeatures
    spec = lofts.createInput(OP.NewBodyFeatureOperation)
    for i, plane in enumerate(
        (r.xYConstructionPlane, r.constructionPlanes.itemByName("Tendon taper end"))
    ):
        s = r.sketches.add(plane)
        s.name = ("Base", "Tip")[i] + " | reference cord"
        x = SPEC["offsets"][i] / 10
        ring = s.sketchCurves.sketchCircles.addByCenterRadius(P(x, 0, 0), 0.039)
        ring.centerSketchPoint.isFixed = True
        dia = s.sketchDimensions.addDiameterDimension(ring, P(x + 0.22, 0.21, 0))
        dia.parameter.expression = "CordDiameter"
        spec.loftSections.add(s.profiles.item(0))
        s.isLightBulbOn = False
    spec.isSolid = True
    strand = verify(lofts.add(spec), "Reference tendon | separate solid")
    items = C.ObjectCollection.create()
    items.add(strand.bodies.item(0))
    patterns = r.features.circularPatternFeatures
    spec = patterns.createInput(items, r.zConstructionAxis)
    spec.quantity = V("6")
    spec.totalAngle = V("360 deg")
    spec.isSymmetric = False
    verify(patterns.add(spec), "Six removable reference tendons")
    gold = tint(app, d, "Tendon gold", (250, 150, 24))
    assert r.bRepBodies.count == 7
    k = 0
    for b in r.bRepBodies:
        if b.volume < 1:
            k += 1
            b.name = f"Reference tendon {k:02}"
            b.appearance = gold
    assert k == 6 and arm.isSolid
    archive(app, d, "-routed")
