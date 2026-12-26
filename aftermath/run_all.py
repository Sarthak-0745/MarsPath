"""MarsPath aftermath: one test for all methods on the 50 corrected maps and the cup traps.
Run from the repo root:  python aftermath/run_all.py
Writes aftermath/results.csv
"""
import sys, csv, heapq, numpy as np
from pathlib import Path
R = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(R))
from mars_rl_project.data_processing import evaluate_on_real_terrain as ev
from mars_rl_project.environments import MarsTerrainEnv
from mars_rl_project.environments.terrain_generator import IMPASSABLE
from mars_rl_project.environments.mars_terrain_env import PATCH_RADIUS as V
from mars_rl_project.masking.terrain_history_mask import TerrainHistoryActionMaskWrapper as W
from mars_rl_project.masking.history_mask import _ACTIONS

def astar(blocked, s, g):
    h = lambda p: max(abs(p[0]-g[0]), abs(p[1]-g[1]))
    n = len(blocked); q = [(h(s), 0, s)]; par = {s: None}; cost = {s: 0}
    while q:
        _, c, p = heapq.heappop(q)
        if p == g:
            path = []
            while p != s: path.append(p); p = par[p]
            return path[::-1]
        if c > cost[p]: continue
        for dr, dc in _ACTIONS.values():
            x = (p[0]+dr, p[1]+dc)
            if 0 <= x[0] < n and 0 <= x[1] < n and not blocked[x] and c+1 < cost.get(x, 10**9):
                cost[x] = c+1; par[x] = p; heapq.heappush(q, (c+1+h(x), c+1, x))
    return None

def run(grid, start, goal, max_steps=200):
    true = np.isin(grid, list(IMPASSABLE)); known = np.zeros_like(true); p = tuple(start); goal = tuple(goal)
    for t in range(1, max_steps+1):
        r0, c0 = max(0, p[0]-V), max(0, p[1]-V)
        known[r0:p[0]+V+1, c0:p[1]+V+1] = true[r0:p[0]+V+1, c0:p[1]+V+1]
        path = astar(known, p, goal)
        if not path: return False, t
        p = path[0]; assert not true[p]
        if p == goal: return True, t
    return False, max_steps

def simple_rule(grid, start, goal, H=15):
    env = W(MarsTerrainEnv(max_steps=200), history_len=H)
    env.reset(options={"fixed_grid": grid, "fixed_start": start, "fixed_goal": goal})
    while True:
        p = env.unwrapped._pos; g = env.unwrapped._goal
        a = int(min(np.flatnonzero(env.action_masks()), key=lambda a: np.hypot(p[0]+_ACTIONS[a][0]-g[0], p[1]+_ACTIONS[a][1]-g[1])))
        _, _, term, trunc, info = env.step(a)
        if term or trunc: return info["termination_reason"] == "success", info["steps"]

def cup(w, d):
    grid = np.zeros((50, 50), int); r0, back = 25, 30; bad = list(IMPASSABLE)[0]
    grid[r0-w//2-1:r0+w//2+2, back] = bad
    grid[r0-w//2-1, back-d:back+1] = bad; grid[r0+w//2+1, back-d:back+1] = bad
    return grid, (r0, 10), (r0, 45)

rows = []
def add(test, method, success, seed_sd=""):
    rows.append([test, method, round(float(success), 1), seed_sd])
    print(f"{test:14s} {method:34s} {success:6.1f} {seed_sd}", flush=True)

maps = ev.load_maps(R/"data/processed_v2")
assert len(maps) == 50, f"expected 50 maps in data/processed_v2, found {len(maps)}"
cases = [(m["grid"], tuple(int(v) for v in m["start"]), tuple(int(v) for v in m["goal"])) for m in maps]
add("corrected_maps", "planner with map memory", 100*np.mean([run(*c)[0] for c in cases]))
add("corrected_maps", "simple rule + mask", 100*np.mean([simple_rule(*c)[0] for c in cases]))
for w, d in [(3,3), (5,5), (9,8), (15,12), (21,15)]:
    add(f"cup_{w}x{d}", "planner with map memory", 100*run(*cup(w, d))[0])
    add(f"cup_{w}x{d}", "simple rule + mask", 100*simple_rule(*cup(w, d))[0])

traps = [dict(maps[0], grid=g, start=s0, goal=g1) for g, s0, g1 in (cup(*c) for c in [(3,3), (5,5), (9,8), (15,12), (21,15)])]

for label, pattern, kw in [("baseline", "{a}_{d}", {}),
                           ("history mask", "{a}_masked_{d}", dict(masked=True)),
                           ("history + terrain mask", "{a}_maskedterrain_{d}", dict(masked=True, terrain_mask=True))]:
    for a in ["dqn", "ppo"]:
        for d in ["easy", "medium", "hard"]:
            scores, trap_scores = [], []
            for s in range(5):
                cls = ev.ALGO_CLASSES[a]["masked" if kw else "unmasked"]
                model = cls.load(str(R/f"models/{pattern.format(a=a, d=d)}_seed{s}/final_model.zip"), device="cpu")
                scores.append(100*ev.evaluate_model_on_maps(model, maps, **kw)["success_rate"])
                trap_scores.append(100*ev.evaluate_model_on_maps(model, traps, **kw)["success_rate"])
            add("corrected_maps", f"{a.upper()} {d}, {label}", np.mean(scores), round(float(np.std(scores, ddof=1)), 1))
            add("5_cup_traps", f"{a.upper()} {d}, {label}", np.mean(trap_scores), round(float(np.std(trap_scores, ddof=1)), 1))

with open(Path(__file__).with_name("results.csv"), "w", newline="") as f:
    out = csv.writer(f); out.writerow(["test", "method", "success_percent", "sd_over_5_seeds"]); out.writerows(rows)
print("saved aftermath/results.csv")
