"""Record simulated RRT branches for the planner's two PCA views."""
import numpy as np

import guided_cem
from path_rollout import MAPPING, NEWTONS_PER_KGF, STEP


def motor(loads):
    commands = np.empty(6)
    commands[list(MAPPING)] = np.rint(np.asarray(loads) / STEP) * STEP
    return commands.tolist()


class TreePlot:
    def __init__(self, targets, references, publish):
        self.targets = [
            dict(xyz=xyz, motor=motor(np.asarray(ref["force_n"]) / NEWTONS_PER_KGF))
            for xyz, ref in zip(targets, references, strict=True)
        ]
        self.preview = guided_cem.live_projection(self.targets, publish)
        self.nodes = []
        self.frames = []
        self.branches = {b"": 0}

    def add(self, parent, xyz, loads, status):
        self.nodes.append(dict(parent=parent, xyz=xyz, motor=motor(loads), status=status))
        return len(self.nodes) - 1

    def branch(self, path, xyz, status):
        # A prefix identifies the complete control history, even when two
        # parents have the same tip position or final tendon commands.
        parent = self.branches[path[:-1].tobytes()]
        index = self.add(parent, xyz, path[-1, :6], status)
        if status == "Retained":
            self.branches[path.tobytes()] = index

    def frame(self, title, ids, summary):
        self.frames.append(dict(title=title, ids=ids, summary=summary))
        # Live batches have local indices. Replay uses the global node table.
        local = {index: i for i, index in enumerate(ids)}
        batch = [dict(self.nodes[i], parent=local.get(self.nodes[i]["parent"])) for i in ids]
        self.preview(batch, title)

    def growth(self, title, first):
        ids = list(self.branches.values())
        ids.extend(i for i in range(first, len(self.nodes)) if self.nodes[i]["status"] != "Retained")
        self.frame(title, ids, f"{len(self.branches)-1} tree edges")

    def closures(self, title, paths, traces, retained, blocked=()):
        # The final ramp is resampled. Connect it to the unchanged prefix,
        # then show the shape after holding that command.
        ids = [0]
        for path, trace in zip(paths, traces, strict=True):
            parent = self.branches[path[:-1].tobytes()]
            ancestor = parent
            while ancestor not in ids:
                ids.append(ancestor)
                ancestor = self.nodes[ancestor]["parent"]
            key = path.tobytes()
            status = "Retained" if key in retained else "Alternative"
            if key in blocked:
                status = "Blocked"
            for end in trace["ends"][-2:]:
                xyz = trace["xyz"][np.searchsorted(trace["ticks"], end)]
                parent = self.add(parent, xyz, path[-1, :6], status)
                ids.append(parent)
        self.frame(title, ids, f"{len(paths)} candidates")

    def finish(self, path, trace, release_knot, verified):
        ids = [0]
        for i, (row, end) in enumerate(zip(path, trace["ends"], strict=True)):
            xyz = trace["xyz"][np.searchsorted(trace["ticks"], end)]
            ids.append(self.add(ids[-1], xyz, row[:6], "Verified" if verified else "Attempt"))
            if i >= release_knot:
                self.nodes[-1]["release"] = ids[release_knot]
            if i + 1 == release_knot:
                self.frames.append(dict(title="Selected approach", ids=ids.copy()))
        self.frames.append(dict(title="Verified grasp and release" if verified else "Unverified attempt",
                                ids=ids))
        views = guided_cem.search_views(self.nodes, self.targets)
        nodes = [{k: n[k] for k in ("parent", "status", "release") if k in n} for n in self.nodes]
        return dict(nodes=nodes, views=views, frames=self.frames)
