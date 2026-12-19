"""Restore local-only relative paths. No downloads, execution or overwrites."""
import os
from pathlib import Path

PROJECT = Path(__file__).resolve().parent
ROOT = PROJECT.parents[1]
DATA = ROOT/'data'/PROJECT.name
NUM = ROOT/'numeric-rigidlink/research'/PROJECT.name
CHIP = PROJECT/'deployment_loihi'
PAPER = ROOT/'manuscript'/PROJECT.name


def link(dest, source):
    dest.parent.mkdir(parents=True, exist_ok=True)
    relative = os.path.relpath(source, dest.parent)
    if dest.is_symlink() and os.readlink(dest) == relative:
        return
    if dest.is_symlink() or dest.exists():
        raise FileExistsError(f'Existing path left untouched: {dest}')
    dest.symlink_to(relative)


def restore():
    for key in ('build', 'results'):
        (DATA/'simulation'/key).mkdir(parents=True, exist_ok=True)
        link(NUM/key, DATA/'simulation'/key)
    for src in (DATA/'models').glob('*'):
        link(PROJECT/'experiment'/src.name, src)
    for name in ('main.tex','supplement.tex','field_rows.tex','references.tex',
                 'ieeeconf.cls','figures','paper.pdf','supplement.pdf','paper-source.zip'):
        link(NUM/name, PAPER/name)
    link(NUM/'PROGRESS.md', PAPER/'progress_report.md')
    link(PAPER/'presentation', DATA/'media/presentation')
    for src in (DATA/'loihi').iterdir():
        if src.name == 'marker_pilot':
            for pilot in src.glob('*.npz'):
                link(CHIP/src.name/pilot.name, pilot)
        else:
            link(CHIP/src.name, src)
    for src in (DATA/'media').glob('*.mp4'):
        owner = NUM if src.name in ('demo.mp4', 'sensory.mp4') else CHIP
        link(owner/src.name, src)
    link(PROJECT/'sessions', DATA/'loihi/build/marker')
    link(PROJECT/'experiment/async_session', DATA/'loihi/build/async/physical')
    link(PROJECT/'experiment/teacher_sessions', DATA/'experiments/RC11/archives')


if __name__ == '__main__':
    restore()
