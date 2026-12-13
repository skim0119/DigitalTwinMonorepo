from layout import z, r
import numpy as np
import Sofa
import SofaRuntime

SofaRuntime.importPlugin("Sofa.Component")
SofaRuntime.importPlugin("SoftRobots")

angles = np.arange(6) * np.pi / 3


def mesh(n):
    # Triangular prism sectors, consistent diagonal on shared faces
    phi = np.arange(n) * 2 * np.pi / n
    xy = np.vstack(([0.0, 0.0], np.c_[np.cos(phi), np.sin(phi)]))
    pts = np.vstack([np.c_[xy * rad, np.full(n + 1, h)] for rad, h in zip(r, z)])
    cells = []
    d = n + 1
    for j in range(len(z) - 1):
        for i in range(n):
            a, b, c = np.sort([0, i + 1, (i + 1) % n + 1]) + j * d
            cells.extend(
                [[a, b, c, c + d], [a, b, b + d, c + d], [a, a + d, b + d, c + d]]
            )
    cells = np.array(cells)
    P = pts[cells]
    neg = np.linalg.det(P[:, 1:] - P[:, :1]) < 0
    cells[neg, :2] = cells[neg, 1::-1]
    return pts, cells


class Arm:
    def __init__(self, n=12, dt=0.0025, balls=np.array([[0.0, 0.0, 1000.0, 14.0]])):
        root = self.root = Sofa.Core.Node("root")
        root.dt = dt
        root.gravity = [0.0, 0.0, 0.0]
        root.addObject("FreeMotionAnimationLoop")
        self.solver = root.addObject(
            "BlockGaussSeidelConstraintSolver",
            tolerance=1e-7,
            maxIterations=200,
            computeConstraintForces=True,
        )
        root.addObject("CollisionPipeline")
        root.addObject("BruteForceBroadPhase")
        root.addObject("BVHNarrowPhase")
        root.addObject(
            "MinProximityIntersection", alarmDistance=1.0, contactDistance=0.0
        )
        root.addObject(
            "CollisionResponse",
            response="FrictionContactConstraint",
            responseParams="mu=0",
        )
        arm = root.addChild("arm")
        arm.addObject("EulerImplicitSolver", rayleighStiffness=0.08, rayleighMass=0.0)
        arm.addObject("SparseLDLSolver", template="CompressedRowSparseMatrixMat3x3d")
        pts, cells = mesh(n)
        arm.addObject(
            "TetrahedronSetTopologyContainer",
            position=pts.tolist(),
            tetras=cells.tolist(),
        )
        self.dofs = arm.addObject(
            "MechanicalObject", template="Vec3", position=pts.tolist()
        )
        arm.addObject("UniformMass", totalMass=0.00015)
        arm.addObject(
            "TetrahedronFEMForceField",
            method="large",
            youngModulus=1.0,
            poissonRatio=0.3,
        )
        arm.addObject("FixedProjectiveConstraint", indices=list(range(n + 1)))
        arm.addObject("LinearSolverConstraintCorrection")
        skin = arm.addChild("skin")
        grid = np.linspace(0, z[-1], 101)
        skin.addObject(
            "MechanicalObject", position=np.c_[grid * 0, grid * 0, grid].tolist()
        )
        skin.addObject(
            "SphereCollisionModel", listRadius=np.interp(grid, z, r).tolist(), group=1
        )
        skin.addObject("BarycentricMapping")
        self.cables = []
        self.paths = []
        for i, a in enumerate(angles):
            child = arm.addChild("tendon" + str(i))
            path = np.c_[0.74 * r * np.cos(a), 0.74 * r * np.sin(a), z]
            self.paths.append(
                child.addObject("MechanicalObject", position=path[1:].tolist())
            )
            self.cables.append(
                child.addObject(
                    "CableConstraint",
                    indices=list(range(20)),
                    pullPoint=path[0].tolist(),
                    valueType="force",
                    value=[0.0],
                )
            )
            child.addObject("BarycentricMapping")
        self.n = n
        world = root.addChild("obstacle")
        self.obj = world.addObject(
            "MechanicalObject", position=(balls[:, :3] + [0, 0, 1000]).tolist()
        )
        self.collider = world.addObject(
            "SphereCollisionModel",
            listRadius=balls[:, 3].tolist(),
            simulated=False,
            moving=True,
        )

        Sofa.Simulation.init(root)
        self.rest = np.array([c.cableInitialLength.value for c in self.cables])

    def step(self, cmd):
        pos = np.array([p.position.array() for p in self.paths])
        start = np.c_[
            0.74 * r[0] * np.cos(angles), 0.74 * r[0] * np.sin(angles), angles * 0
        ]
        delta = self.rest - np.linalg.norm(
            np.diff(pos, axis=1, prepend=start[:, None, :]), axis=2
        ).sum(1)
        f = 2 * np.maximum(cmd - delta, 0.0)
        for c, t in zip(self.cables, f):
            c.value.value = [float(t * self.root.dt.value)]
        Sofa.Simulation.animate(self.root, self.root.dt.value)
        impulses = self.solver.constraintForces.array()
        np.testing.assert_allclose(impulses[-6:], f * self.root.dt.value, atol=1e-8)
        # The frictionless response has a single scalar per active contact.
        # Cable impulses are last and are checked against all six commands.
        if np.any(impulses[:-6] < -1e-9):
            raise RuntimeError("Unexpected negative normal impulse")
        contact = impulses[:-6].sum() / self.root.dt.value
        return self.dofs.position.array()[:: self.n + 1].copy(), f, contact
