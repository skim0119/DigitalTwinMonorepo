"""Paired horizontal R16 study with independently varied station and angle."""
import argparse
import csv
import json
from datetime import datetime, timezone
from pathlib import Path
from time import perf_counter

from posture import CASES, ROOT
import twin_compute


def sweep(host):
    folder = ROOT/"data/grab-cylinder"/datetime.now(timezone.utc).strftime("goals-%Y%m%dT%H%M%SZ")
    folder.mkdir(parents=True)
    print(folder, flush=True)
    center, axis, radius = CASES["horizontal"]
    cfg = dict(cylinder=f"arm_cyl_{radius}mm", length_mm=180)
    geom = dict(center_mm=center, axis=list(map(float,axis)))
    for d in (-1, 1):
        requests = [[d,z,a] for z in (-20,0,20) for a in (75,90,105)]
        start = perf_counter()
        result = twin_compute.compute(host, "posture", cfg, geom, 1, print,
                                      sign=d, requests=requests, rounds=4)
        result.update(requests=requests, cfg=cfg, geom=geom, elapsed=perf_counter()-start)
        (folder/f"results-{d:+}.json").write_text(json.dumps(result,allow_nan=False))
        print(d, result["elapsed"])
    return folder


def render(folder):
    from PIL import Image, ImageDraw
    from render_posture import BG, Hold, native, text, TEAL, SLATE, RULE
    from policy import NEWTONS_PER_KGF

    draw = native()
    sheet = Image.new("RGB", (1600, 2210), BG)
    text(sheet, (32, 44), "Horizontal R16   /   Settled grasps", 38, True)
    text(sheet, (32, 94), "Oblique and tip views    ·    Match requires a held wrap within 5 mm and 5° of the target", 25, color=SLATE)
    text(sheet, (32, 158), "Requested", 26, True)
    rows = []
    for j, direction in enumerate(("Clockwise", "Counterclockwise")):
        d = 2*j-1
        data = json.loads((folder/f"results-{d:+}.json").read_text())
        x = 220+j*690
        text(sheet, (x, 158), direction, 28, True)
        for i, ((_, z, a), choices) in enumerate(zip(data["requests"], data["choices"], strict=True)):
            best = choices[0]
            r = best["report"]
            h = Hold(dict(best, cfg=data["cfg"], geom=data["geom"]), draw)
            y = 190+i*224
            if not j:
                ImageDraw.Draw(sheet).line((30,y,1570,y), fill=RULE, width=2)
                text(sheet, (32,y+90), f"{z:+} mm", 30, True)
                text(sheet, (32,y+132), f"{a}°", 30, True)
            sheet.paste(h.overview(-30,2,False).resize((210,216)), (x,y+4))
            crop = h.render.view(h.mesh,0,0,(0,0),134/(h.radius+26),(316,316),2)
            sheet.paste(crop.resize((180,180)), (x+220,y+22))
            u, v = r["axial_mm"], r["angle_deg"]
            valid = u is not None and v is not None
            dz, da = (u-z,v-a) if valid else (None,None)
            match = best["held"] and valid and max(abs(dz),abs(da)) <= 5
            status = "Match" if match else "Held" if best["held"] else "Attempt"
            text(sheet,(x+418,y+60),status,24,True,TEAL if match else SLATE)
            label = f"{u:+.1f} mm   {v:.1f}°" if valid else "Unmeasured"
            text(sheet,(x+418,y+108),label,26,True)
            text(sheet,(x+418,y+156),f'{r["turn"]:.1f}° wrap',22,color=SLATE)
            rows.append(dict(direction=direction, target_mm=z, target_deg=a, error_mm=dz,
                             error_deg=da, held=best["held"], match=match, **r,
                             **{f"guide_{k}_kgf":f/NEWTONS_PER_KGF for k,f in enumerate(best["force_n"])}))
    sheet.save(folder/"goals.png")
    with (folder/"goals.csv").open("w",newline="") as out:
        writer = csv.DictWriter(out, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host",default="kole")
    parser.add_argument("--render",type=Path)
    args = parser.parse_args()
    render(args.render or sweep(args.host))
