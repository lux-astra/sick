"""Benchmark people detection on simulated scenes with known ground truth.

    .venv/bin/python tools/evaluate.py                     # current detector, all scenes
    .venv/bin/python tools/evaluate.py --baseline DIR      # also the s3000 package in DIR/s3000
    .venv/bin/python tools/evaluate.py --only wall         # scenes whose name contains 'wall'

Scenes marked "(real)" add the effects seen in real S3000 recordings: about 3 %
random no-returns, more on dark clothing, flicker at depth edges and rare
heavy-tailed range errors.

Metrics per scene (after a 1 s warm-up):
  recall      share of visible people (>= 2 rays on them) with a person marker within 0.5 m
  false/min   person markers without a real person nearby, in marker-seconds per minute
  id sw       marker ID changes on the same person
  drops/min   a visible, tracked person loses the marker (flicker), per minute and person
  jitter      RMS of marker motion that the person did not make, cm per scan
  error       mean distance marker -> true centre (cm)
  first seen  seconds from a person entering until the first marker
  missed      people never marked at all
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import importlib
import importlib.util
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from s3000.simulator import SCAN_PERIOD, Scene, Walker, demo_scene   # noqa: E402

MATCH = .5
WARMUP = 1.
REAL = dict(noise=.012, dropout=.03, person_dropout=.08, edge_flicker=.25, outliers=.01)


def real(scene):
    for key, value in REAL.items():
        setattr(scene, key, value)
    return scene


def scenes():
    chair = [(1.6 + dx, 4.2 + dy, .015) for dx in (0, .42) for dy in (0, .42)]
    clutter = [(-2.8, 2.4, .11), (2.7, 2.0, .1), *chair, (-1, 3, .2, 5.), (2, 5.5, .06, 8., 20.)]

    def crossing():
        return Scene(walkers=[
            Walker([(-4, 2), (4, 2)], speed=1.1, start=1.5),
            Walker([(4, 3.2), (-4, 3.2)], speed=.8, start=2.),
            Walker([(-3, 5.5), (3, 1.5)], speed=1.3, start=3.),
            Walker([(2.5, 6), (-2.5, 6), (-2.5, 4.5)], speed=1., start=4.),
        ])

    def stop():
        return Scene(walkers=[Walker([(-4, 3), (0, 3)], speed=1., start=1.5, pauses={1: 20.})])

    def far():
        return Scene(half_width=10, depth=12, walkers=[
            Walker([(-5, 7.5), (5, 7.5)], speed=1., start=1.5),
            Walker([(4, 9), (-4, 9)], speed=1.2, start=2.)])

    return {
        'demo': lambda: (demo_scene(), 40.),
        'crossing 4': lambda: (crossing(), 40.),
        'clutter, no people': lambda: (Scene(posts=clutter), 40.),
        'stops 20 s': lambda: (stop(), 40.),
        'far 7-9 m': lambda: (far(), 30.),
        'demo (real)': lambda: (real(demo_scene()), 40.),
        'crossing 4 (real)': lambda: (real(crossing()), 40.),
        'clutter (real)': lambda: (real(Scene(posts=clutter)), 40.),
        'stops 20 s (real)': lambda: (real(stop()), 40.),
        'far 7-9 m (real)': lambda: (real(far()), 30.),
        'side by side (real)': lambda: (real(Scene(walkers=[
            Walker([(-4, 3), (4, 3)], speed=.9, start=1.5),
            Walker([(-4, 3.65), (4, 3.65)], speed=.9, start=1.5),
            Walker([(4, 5.2), (-4, 5.2)], speed=1., start=2., stance=.15),
            Walker([(4, 5.65), (-4, 5.65)], speed=1., start=2., stance=.15)])), 40.),
        'along walls (real)': lambda: (real(Scene(posts=[(-4.2, 5.5, .1)], walkers=[
            Walker([(-4.7, 1), (-4.7, 6.3)], speed=.9, start=1.5),
            Walker([(4.5, 6.6), (-4, 6.6)], speed=1., start=2.)])), 40.),
        'slow stop-and-go (real)': lambda: (real(Scene(walkers=[
            Walker([(-3, 2.5), (-1, 3.5), (1, 2.5), (3, 3.5)], speed=.4, start=1.5,
                   pauses={1: 3., 2: 3., 3: 3., 0: 3.}),
            Walker([(2, 5.5), (-2, 5.5)], speed=.3, start=3., pauses={1: 5.})])), 50.),
        'radial walkers (real)': lambda: (real(Scene(walkers=[
            Walker([(.5, 1.), (.8, 6.)], speed=1., start=1.5),
            Walker([(-2, 6.), (-2.8, 1.5)], speed=1.2, start=2.)])), 40.),
        'torso height (real)': lambda: (real(Scene(walkers=[
            Walker([(-4, 2.5), (4, 3.5)], speed=1., start=1.5, shape='body'),
            Walker([(4, 5), (-4, 4.5)], speed=1.2, start=2., shape='body'),
            Walker([(-2, 6), (2, 6), (0, 4)], speed=.8, start=3., shape='body', pauses={2: 5.})])), 40.),
    }


def load_detector(base):
    """Detector class from the s3000 package in `base`, or the current one."""
    if base is None:
        from s3000.detection import Detector
        return Detector
    package = Path(base).resolve() / 's3000'
    name = 'baseline_s3000'
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, package / '__init__.py',
                                                      submodule_search_locations=[str(package)])
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return importlib.import_module(name + '.detection').Detector


def run(scene, duration, detector):
    angles = tuple(scene.angles)
    recall_hits = recall_total = false_frames = frames = switches = drops = 0
    errors, jitter, first_seen, entered = [], [], {}, {}
    last_id, last = {}, {}              # person -> marker id; person -> (marker pos, true pos, matched)
    person_time = 0.
    for n in range(int(duration / SCAN_PERIOD)):
        t = n * SCAN_PERIOD
        ranges, owner = scene.ranges(t, with_owner=True)
        scan = SimpleNamespace(distances=tuple(np.round(ranges, 2)), angles=angles, status=0, number=n)
        people = detector.update(scan, t).people
        if t < WARMUP:
            continue
        frames += 1
        markers = [np.array([p.x, p.y]) for p in people]
        used = set()
        for k, centre, visible in scene.truth(t, owner):
            if visible:
                entered.setdefault(k, t)
                person_time += SCAN_PERIOD
            best = min(((np.linalg.norm(m - centre), i) for i, m in enumerate(markers) if i not in used),
                       default=(np.inf, None))
            matched = best[0] <= MATCH
            previous = last.get(k)
            if matched:
                used.add(best[1])
                errors.append(best[0])
                first_seen.setdefault(k, t)
                pid = people[best[1]].id
                if k in last_id and last_id[k] != pid:
                    switches += 1
                elif previous and previous[2]:
                    jitter.append(np.linalg.norm((markers[best[1]] - previous[0]) - (centre - previous[1])))
                last_id[k] = pid
                last[k] = (markers[best[1]], centre, True)
            else:
                if visible and previous and previous[2]:
                    drops += 1
                last[k] = (None, centre, False)
            if visible:
                recall_total += 1
                recall_hits += matched
        false_frames += len(markers) - len(used)
    minutes = frames * SCAN_PERIOD / 60
    latency = [first_seen[k] - entered[k] for k in entered if k in first_seen]
    return {
        'recall': recall_hits / recall_total if recall_total else float('nan'),
        'false/min': false_frames * SCAN_PERIOD / minutes,
        'id sw': switches,
        'drops/min': drops / (person_time / 60) if person_time else float('nan'),
        'jitter': 100 * float(np.sqrt(np.mean(np.square(jitter)))) if jitter else float('nan'),
        'error': 100 * float(np.mean(errors)) if errors else float('nan'),
        'first seen': float(np.mean(latency)) if latency else float('nan'),
        'missed': len(entered) - len(latency),
    }


def job(args):
    name, base = args
    scene, duration = scenes()[name]()
    return run(scene, duration, load_detector(base)())


COLUMNS = ('recall', 'false/min', 'id sw', 'drops/min', 'jitter', 'error', 'first seen', 'missed')


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--baseline', metavar='DIR', help='directory containing another s3000 package')
    parser.add_argument('--only', default='', help='run only scenes whose name contains this text')
    parser.add_argument('--jobs', type=int, default=None, help='parallel processes (default: all cores)')
    args = parser.parse_args()
    detectors = {'new': None}
    if args.baseline:
        detectors = {'base': args.baseline, 'new': None}
    names = [name for name in scenes() if args.only in name]
    work = [(name, base) for name in names for base in detectors.values()]
    with ProcessPoolExecutor(args.jobs) as pool:
        results = list(pool.map(job, work))
    print(f"{'scene':26} {'':4} " + ' '.join(f'{c:>10}' for c in COLUMNS))
    totals = {label: [] for label in detectors}
    for (name, base), result in zip(work, results):
        label = next(k for k, v in detectors.items() if v == base)
        totals[label].append(result)
        print(f'{name:26} {label:4} ' + ' '.join(
            f'{result[c]:>10.2f}' if isinstance(result[c], float) else f'{result[c]:>10}' for c in COLUMNS))
    print()
    for label, rows in totals.items():
        summary = {c: np.nanmean([r[c] for r in rows]) for c in COLUMNS}
        summary['id sw'] = sum(r['id sw'] for r in rows)
        summary['missed'] = sum(r['missed'] for r in rows)
        summary['false/min'] = sum(r['false/min'] for r in rows)
        print(f"{'TOTAL (mean / sum)':26} {label:4} " + ' '.join(f'{summary[c]:>10.2f}' for c in COLUMNS))


if __name__ == '__main__':
    main()
