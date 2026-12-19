"""Offline progress-governed circle tracking on the calibrated case-12 plant."""
import argparse
import json
from pathlib import Path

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


def run(root, recording):
    import matplotlib.pyplot as plt
    from calibrate_case12 import block, initial_shape
    from case12 import robot
    rows = list(map(json.loads,recording.read_text().splitlines()))
    initial = next(r for r in rows if r['kind']=='initial_shape')
    samples = [r for r in rows if r['kind']=='sample']
    base = Rotation.from_quat(initial['base_quat'])
    fit = json.loads((root/'case12_calibration.json').read_text())
    model_base = Rotation.from_euler('z',fit['model_to_base_yaw_rad'])
    native_indices = np.argsort(fit['native_to_model'])
    columns = [[] for _ in range(6)]
    for folder in sorted(root.glob('motor*kgf')):
        motor,_,cycles = block(folder)
        columns[motor].extend(d[4:]/d[0] for _,d in cycles)
    gain = base.apply(np.median(columns,axis=1)).T
    controller = ProgressFeedback(gain)
    hz = 30
    plant,_ = robot(output_hz=hz,substeps=1)
    plant.tendon_gains[:] = fit['model_gains']
    markers = model_base.inv().apply([initial['l2_base_mm'],initial['tip_base_mm']])
    residual = initial_shape(plant,*markers,fit['l2_station_mm'])
    transform = base*model_base
    cmd = np.array(samples[0]['command'])
    load = np.array(samples[0]['load'])
    log = []
    crossings = []
    for k in range(300*hz):
        xyz = transform.apply(1000*plant.ends[-1])
        if k%3==0:
            previous = (controller.acquired, controller.laps)
            target = controller.update(xyz,cmd,3/hz)
            if previous != (controller.acquired, controller.laps):
                crossings.append(k)
        log.append([k/hz,*xyz,controller.acquired,controller.phase,controller.angle,*cmd])
        if controller.laps == 2:
            break
        cmd += np.clip(target-cmd,-RATE/hz,RATE/hz)
        load += (-np.expm1(-1/(hz*.30)))*(cmd-load)
        plant.advance_frame((9.80665*load[native_indices])[None,:])
    a=np.array(log)
    print('shape residual',residual,'sim initial world',a[0,1:4],'measured',base.apply(initial['tip_base_mm']))
    print('final time/acquired/phase/angle',a[-1,[0,4,5,6]])
    if len(crossings) != 3:
        raise RuntimeError(f'Incomplete laps at {a[-1,1:7]}')
    np.savez_compressed(root/'tuned-circle.npz', crossings=crossings,time_s=a[:,0],world_xyz_mm=a[:,1:4],
                        acquired=a[:,4].astype(bool),reference_phase_rad=a[:,5],tip_angle_rad=a[:,6],
                        native_command_kgf=a[:,7:])
    hw_t=np.array([s['t'] for s in samples])
    hw_xyz=Rotation.from_quat([s['base_quat'] for s in samples]).apply([s['xyz'] for s in samples])
    fig,axes=plt.subplots(1,2,figsize=(10,5),layout='constrained')
    reference=np.array([point(p) for p in np.linspace(0,2*np.pi,361)])
    colors = ['#00788a', '#c55529']
    for lap in range(2):
        v=a[crossings[lap]:crossings[lap+1]+1]
        closure=np.linalg.norm(v[-1,1:3]-v[0,1:3])
        print(f'Lap {lap+1}: closure {closure:.3f} mm, duration {v[-1,0]-v[0,0]:.1f} s')
        axes[0].plot(*v[:,1:3].T,color=colors[lap],lw=2,label=f'Lap {lap+1}')
        h=(hw_t>=15+lap*PERIOD)&(hw_t<15+(lap+1)*PERIOD)
        axes[1].plot(*hw_xyz[h,:2].T,color=colors[lap],lw=1.5)
    for ax in axes:
        ax.plot(*reference[:,:2].T,'k--',lw=.9,label='35 mm reference')
        ax.set(aspect='equal',xlabel='World X from base (mm)',ylabel='World Y from base (mm)')
        ax.grid(alpha=.2)
    axes[0].plot(*controller.anchor,'ko',ms=4,label='Lap start and finish')
    axes[0].set(title='Closure-controlled simulation',xlim=(-45,45),ylim=(-45,45))
    axes[0].legend(fontsize=8,loc='upper center',bbox_to_anchor=(.5,-.14),ncol=2)
    axes[1].set_title('Previous hardware MPC · lap 2 incomplete')
    fig.savefig(root/'tuned-circle.png',dpi=180)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('dataset',type=Path)
    parser.add_argument('previous_mpc',type=Path)
    args=parser.parse_args()
    run(args.dataset,args.previous_mpc)
