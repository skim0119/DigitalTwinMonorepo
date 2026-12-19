"""Arc-length references for the physical tip controller, in world XY millimeters."""
import numpy as np
from mpc_path import RADIUS, PERIOD
from progress_circle import HEIGHT, ProgressFeedback


def vertices(shape):
    if shape == 'pi-outline':
        # Simplified italic lowercase pi glyph, scaled to the previous 35 mm workspace.
        return .85*np.array([[-24.3,28.3],[28,28.3],[26.2,19.3],[19.4,19.3],
            [12.8,-14.3],[12.7,-18.4],[15.4,-20.8],[19.9,-20.6],[18.6,-27],
            [11.3,-28.3],[4.9,-26.5],[3.2,-23.1],[3.2,-17.2],[10.2,19.3],
            [-10,19.3],[-18.8,-26.4],[-28,-26.4],[-19.1,19.3],[-26.1,19.3],[-24.3,28.3]])
    if shape == 'infinity':
        t = np.linspace(0,2*np.pi,241)
        return RADIUS*np.column_stack((np.sin(t), .5*np.sin(2*t)))
    if shape == 'pentagram':
        angles = np.pi/2 + np.arange(6)*4*np.pi/5
        radii = np.full(angles.shape,RADIUS)
    elif shape == 'star-outline':
        angles = np.pi/2 + np.arange(11)*np.pi/5
        radii = RADIUS*np.where(np.arange(11)%2, np.sin(np.pi/10)/np.sin(3*np.pi/10), 1.)
    else:
        raise ValueError(shape)
    return radii[:,None]*np.column_stack((np.cos(angles),np.sin(angles)))


class ShapeFeedback(ProgressFeedback):
    def __init__(self, gain, shape):
        super().__init__(gain, acquisition_mm=1., closure_mm=1.)
        self.vertices = vertices(shape)
        self.ends = np.r_[0.,np.cumsum(np.linalg.norm(np.diff(self.vertices,axis=0),axis=1))]
        self.corner_stops = shape != 'infinity'
        self.segment = 0
        self.distance = 0.
        self.reference_xy = self.vertices[0].copy()

    def update(self, xyz, cmd, dt, *, pending_xy=None):
        xy = xyz[:2]
        if not self.acquired and np.linalg.norm(xy-self.vertices[0]) < self.acquisition_mm:
            self.acquired = True
            self.anchor = xy.copy()
        gap = np.linalg.norm(xy-self.reference_xy)
        before = self.distance
        if self.acquired:
            advance = 2*np.pi*RADIUS/PERIOD * dt * np.clip(1-gap/10,0,1)
            limit = self.ends[self.segment+1] if self.corner_stops else self.ends[-1]
            self.distance = min(limit,self.distance+advance)
        if not self.corner_stops:
            self.segment = min(len(self.ends)-2,np.searchsorted(self.ends,self.distance,side='right')-1)
        k = self.segment
        direction = (self.vertices[k+1]-self.vertices[k])/(self.ends[k+1]-self.ends[k])
        self.reference_xy = self.vertices[k]+(self.distance-self.ends[k])*direction
        speed = (self.distance-before)/dt
        self.phase = 2*np.pi*(self.laps+self.distance/self.ends[-1])
        if self.distance >= self.ends[-1]:
            self.reference_xy = self.anchor.copy()
            if np.linalg.norm(xy-self.anchor) < self.closure_mm:
                self.laps += 1
                self.distance = 0.
                self.segment = 0
        elif self.corner_stops and self.distance >= self.ends[k+1] and np.linalg.norm(xy-self.reference_xy)<1.5:
            self.segment += 1
        error = np.r_[self.reference_xy, HEIGHT]-xyz
        return self.force_command(xyz, cmd, dt, error, np.r_[direction,0.],
                                  np.array([-direction[1],direction[0],0.]),speed,pending_xy)
