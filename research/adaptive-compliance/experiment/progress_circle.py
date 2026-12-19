"""Progress-governed circle tracking primitives for the physical study."""

import numpy as np
from scipy.optimize import lsq_linear
from scipy.spatial.transform import Rotation

from mpc_path import CAP, PERIOD, PRELOAD, RADIUS, RATE

HEIGHT = -258.6
END = 4*np.pi


def point(phase):
    return np.array([RADIUS*np.cos(phase), RADIUS*np.sin(phase), HEIGHT])


class ProgressFeedback:
    def __init__(self, gain, *, acquisition_mm=.3, closure_mm=.08, period=PERIOD):
        if not np.isfinite(period) or period <= 0:
            raise ValueError("Circle period must be finite and positive")
        self.omega = 2*np.pi/period
        self.acquisition_mm = acquisition_mm
        self.closure_mm = closure_mm
        self.gain = gain
        self.phase = self.angle = 0.
        self.acquired = False
        self.previous_xy = None
        self.last_xyz = None
        self.velocity = np.zeros(3)
        self.anchor = None
        self.laps = 0

    def update(self, xyz, cmd, dt, *, pending_xy=None):
        xy = xyz[:2]
        if not self.acquired and np.linalg.norm(xy-point(0)[:2]) < self.acquisition_mm:
            self.anchor = xy.copy()
            self.acquired = True
            self.angle = np.arctan2(xy[1],xy[0])
        boundary = 2*np.pi*(self.laps+1)
        speed = 0.
        if self.acquired and np.linalg.norm(xy) > RADIUS/2:
            if self.previous_xy is not None:
                a,b = self.previous_xy,xy
                self.angle += np.arctan2(a[0]*b[1]-a[1]*b[0], a@b)
            self.previous_xy = xy.copy()
            # Slow the reference as tracking error grows. Never lead by more than 15 degrees.
            gap = np.linalg.norm(xy-point(self.phase)[:2])
            step = min(self.omega*dt*np.clip(1-gap/16,0,1),
                       max(0.,self.angle+np.pi/12-self.phase), boundary-self.phase)
            self.phase += step
            speed = step/dt
        else:
            self.previous_xy = None
        error = point(self.phase)-xyz
        if self.acquired and self.phase >= boundary-1e-9:
            error[:2] = self.anchor-xy
            if np.linalg.norm(error[:2]) < self.closure_mm and self.angle >= boundary-.04:
                self.laps += 1
        tangent = RADIUS*np.array([-np.sin(self.phase),np.cos(self.phase),0.])
        normal = np.array([np.cos(self.phase), np.sin(self.phase), 0.])
        return self.force_command(xyz, cmd, dt, error, tangent, normal, speed, pending_xy)

    def force_command(self, xyz, cmd, dt, error, tangent, normal, speed, pending_xy):
        # Count winding and closure from measured poses; anticipate only the control error.
        if pending_xy is not None:
            error[:2] -= pending_xy
        if self.last_xyz is not None:
            self.velocity += .3*((xyz-self.last_xyz)/dt-self.velocity)
        self.last_xyz = xyz.copy()
        desired_velocity = speed*tangent
        # Correct radius independently and damp velocity relative to the moving target.
        velocity = (2*error + 3*(normal@error)*normal + desired_velocity
                    + 1.4*(desired_velocity-self.velocity))
        # Fit a native-order tension rate; penalize unnecessary co-contraction.
        weight = np.array([1.,1.,.12])
        matrix = np.vstack((weight[:,None]*self.gain, 7*np.eye(6)))
        rhs = np.r_[weight*velocity, -.08*(cmd-PRELOAD)]
        rate = lsq_linear(matrix,rhs,bounds=(np.maximum(-RATE,(PRELOAD-cmd)/dt),
                                             np.minimum(RATE,(CAP-cmd)/dt))).x
        return np.clip(cmd+dt*rate,PRELOAD,CAP)
