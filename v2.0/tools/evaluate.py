"""Benchmark people detection on simulated scenes with known ground truth.

    .venv/bin/python tools/evaluate.py                  # new detector
    .venv/bin/python tools/evaluate.py --other DIR      # also a detector package in DIR
                                                        # (PersonTracker API of the old v2.0)

Metrics per scene (after a 1 s warm-up):
  recall      share of visible people (>= 2 rays on them) with a person marker within 0.5 m
  false/min   person markers without a real person nearby, in marker-seconds per minute
  id switches marker ID changes on the same person
  error       mean distance marker -> true centre (m)
  first seen  seconds from a person entering until the first marker
"""
import argparse
import importlib
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from s3000.simulator import SCAN_PERIOD, Scene, Walker, demo_scene   # noqa: E402

MATCH = .5
WARMUP = 1.


def scenes():
    chair = [(1.6 + dx, 4.2 + dy, .015) for dx in (0, .42) for dy in (0, .42)]
    return {
        'demo (2 people, stop, occlusion)': (demo_scene(), 40.),
        'crossing (4 people)': (Scene(walkers=[
            Walker([(-4, 2), (4, 2)], speed=1.1, start=1.5),
            Walker([(4, 3.2), (-4, 3.2)], speed=.8, start=2.),
            Walker([(-3, 5.5), (3, 1.5)], speed=1.3, start=3.),
            Walker([(2.5, 6), (-2.5, 6), (-2.5, 4.5)], speed=1., start=4.),
        ]), 40.),
        'clutter only (no people)': (Scene(posts=[(-2.8, 2.4, .11), (2.7, 2.0, .1), *chair,
                                                  (-1, 3, .2, 5.), (2, 5.5, .06, 8., 20.)]), 40.),
        'person stops for 20 s': (Scene(walkers=[
            Walker([(-4, 3), (0, 3)], speed=1., start=1.5, pauses={1: 20.})]), 40.),
        'far (7-9 m, 0.5 deg)': (Scene(half_width=10, depth=12, walkers=[
            Walker([(-5, 7.5), (5, 7.5)], speed=1., start=1.5),
            Walker([(4, 9), (-4, 9)], speed=1.2, start=2.)]), 30.),
    }


def new_detector():
    from s3000.detection import Detector
    detector = Detector()
    return lambda scan, t: detector.update(scan, t).people


def other_detector(path):
    sys.path.insert(0, str(Path(path).resolve().parent))
    module = importlib.import_module(Path(path).name + '.detection')
    detector = module.PersonTracker(auto_relearn=False)
    return lambda scan, t: detector.update(scan, t).people


def run(scene, duration, detect, every=1):
    angles = tuple(scene.angles)
    recall_hits = recall_total = false_frames = frames = 0
    errors, first_seen, last_id, switches = [], {}, {}, 0
    entered = {}
    for n in range(int(duration / SCAN_PERIOD)):
        t = n * SCAN_PERIOD
        ranges, owner = scene.ranges(t, with_owner=True)
        if n % every:
            continue
        scan = SimpleNamespace(distances=tuple(np.round(ranges, 2)), angles=angles, status=0, number=n)
        people = detect(scan, t)
        if t < WARMUP:
            continue
        frames += 1
        truth = scene.truth(t, owner)
        markers = [np.array([p.x, p.y]) for p in people]
        used = set()
        for k, centre, visible in truth:
            if visible:
                entered.setdefault(k, t)
            best = min(((np.linalg.norm(m - centre), i) for i, m in enumerate(markers) if i not in used),
                       default=(np.inf, None))
            if best[0] <= MATCH:
                used.add(best[1])
                errors.append(best[0])
                first_seen.setdefault(k, t)
                pid = people[best[1]].id
                if k in last_id and last_id[k] != pid:
                    switches += 1
                last_id[k] = pid
            if visible:
                recall_total += 1
                recall_hits += best[0] <= MATCH
        false_frames += len(markers) - len(used)
    minutes = frames * SCAN_PERIOD * every / 60
    latency = [first_seen[k] - entered[k] for k in entered if k in first_seen]
    return {
        'recall': recall_hits / recall_total if recall_total else float('nan'),
        'false/min': false_frames * SCAN_PERIOD * every / minutes,
        'id switches': switches,
        'error': float(np.mean(errors)) if errors else float('nan'),
        'first seen': float(np.mean(latency)) if latency else float('nan'),
        'missed people': len(entered) - len(latency),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--other', help='package directory of another detector (PersonTracker API)')
    parser.add_argument('--other-every', type=int, default=1,
                        help='feed the other detector only every n-th scan (old GUI: 2)')
    args = parser.parse_args()
    detectors = {'new': (new_detector, 1)}
    if args.other:
        detectors['other'] = (lambda: other_detector(args.other), args.other_every)
    columns = ('recall', 'false/min', 'id switches', 'error', 'first seen', 'missed people')
    print(f"{'scene':34} {'detector':8} " + ' '.join(f'{c:>13}' for c in columns))
    for name, (scene, duration) in scenes().items():
        for label, (factory, every) in detectors.items():
            scene.rng = np.random.default_rng(scene.seed)      # same noise for every detector
            result = run(scene, duration, factory(), every)
            print(f'{name:34} {label:8} ' + ' '.join(f'{result[c]:>13.2f}' if isinstance(result[c], float)
                                                    else f'{result[c]:>13}' for c in columns))


if __name__ == '__main__':
    main()
