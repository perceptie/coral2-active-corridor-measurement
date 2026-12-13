"""Execute or report the paired Layer 1 benchmark. All evaluation endpoints stay here."""
import argparse
from collections import Counter, defaultdict
import copy
from dataclasses import asdict
import hashlib
import json
import math
import multiprocessing as mp
import os
from pathlib import Path
import platform
import sys
import time

THREAD_VARS = ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
               "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS")
for variable in THREAD_VARS:
    os.environ[variable] = "1"
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
sys.dont_write_bytecode = True

import numpy as np
ROOT = Path(__file__).resolve().parent.parent
CODE = ROOT if (ROOT / "coral").is_dir() else ROOT / "code"
sys.path.insert(0, str(CODE))
from coral.config import GRASPS, SimConfig
from coral.physics_push_grasp import GraspPose, execute_clear, execute_grasp, feasible_corridors
from coral.raycast_sensor import camera, render
from coral.single_bay_env import SingleBayEnv
from layer1_baselines import METHODS, NAMES, Policy

SUITES = {"nominal":(1.,0.), "exact":(0.,0.), "double_depth":(2.,0.),
          "semantic":(1.,.05), "ood":(1.,0.)}
MODE = {"A":"observe_or_abort", "B":"observe_clear_grasp"}
DEV = range(1800000,1800030)
MAIN = range(1900000,1900100)
OOD = range(2100000,2100050)
GAIN_GRID = (0., .025, .075, .15, .30, .50, .75, .95)
HITS_GRID = (1, 3, 6, 10, 15, 22, 32, 48, 72, 1000)
QUALITY_GRID = (.5, .75, .9)
BOOT = 5000


class FrameNoise:
    """Couple common rays by seed, view and clear count. Keep 3% edge dropout at 2x."""
    def __init__(self, seed, view, clears, scale):
        self.gen = np.random.default_rng(np.random.SeedSequence([seed, view, clears]))
        self.scale = scale
        self.first = True

    def standard_normal(self, shape):
        return self.gen.standard_normal(shape)

    def random(self, shape):
        u = self.gen.random(shape)
        if self.first and self.scale == 2:
            # render compares the first uniform image to .03*scale at edge pixels.
            u = np.minimum(1., 2*u)
        self.first = False
        return u


class PairedEnv(SingleBayEnv):
    def reset(self, *, seed, options):
        self.sensor_seed = seed
        return super().reset(seed=seed, options=options)

    def _observe(self, view):
        self.rng = FrameNoise(self.sensor_seed, view, self.clears, self.config.noise_scale)
        super()._observe(view)


def oracle_push(scene, cfg):
    """Minimum number of strokes in the finite library, first valid path to depth two."""
    def commands(s):
        ordered = sorted(s.clutter, key=lambda o: abs(o.x-s.target.x)+abs(o.y-s.target.y))
        for b in ordered:
            outward = 1 if b.y >= s.target.y else -1
            for dx, sign in ((0,outward),(0,-outward),(.4,outward),(.4,-outward)):
                yield ([b.x,b.y,.025], [dx,sign*(1-dx**2)**.5])
    frontier = [(scene, [])]
    for depth in (1, 2):
        children = []
        for current, path in frontier:
            for pos, direction in commands(current):
                trial = current.copy()
                moved, disturbed, *_ = execute_clear(trial,pos,direction,cfg,measure_gt=False)
                if not moved or disturbed or trial.target.tipped or any(b.tipped for b in trial.clutter):
                    continue
                follow = path+[(pos,direction)]
                if feasible_corridors(trial).any():
                    return follow
                if depth == 1:
                    children.append((trial,follow))
        frontier = children
    return []


class GeometryOracle:
    """Only privileged policy; actions use the same sensor, step costs and extraction physics."""
    def __init__(self, protocol):
        self.protocol = protocol
        self.pushes = []
        self.verified = False

    def act(self, env, obs):
        scene = env._scene
        if not self.pushes:
            feasible = feasible_corridors(scene)
            if feasible.any():
                if not self.verified and (env.clears or not any(
                        GRASPS[i][0] == 0 for i in np.flatnonzero(feasible))):
                    # Geometry-predicted viewpoint over unvisited poses, with an
                    # unoccluded, noiseless look-ahead only inside this oracle.
                    views = np.flatnonzero(~obs["visited"])
                    def visible(v):
                        return np.count_nonzero(render(scene,int(v),SimConfig(noise_scale=0.))[1] == 3)
                    self.verified = True
                    view = max(views, key=visible)
                    return {"action":"observe","view":int(view)}, "oracle_verify"
                return {"action":"grasp","corridor":int(np.flatnonzero(feasible)[0])}, "oracle_feasible"
            if self.protocol == "A":
                return {"action":"abort"}, "oracle_infeasible"
            self.pushes = oracle_push(scene, env.config)
            if not self.pushes:
                return {"action":"abort"}, "oracle_no_unlock"
        pos, direction = self.pushes.pop(0)
        return {"action":"clear","position":pos,"direction":direction}, "oracle_unlock"


def oracle_grasp(env, action):
    # SingleBayEnv takes indices anchored at the sensor fit. With full geometry
    # the commanded pose may be anchored at the true centre. Use the very same
    # physical execute_grasp and charge the actual attempt, including failures.
    assert env.elapsed+env.config.grasp_time <= env.config.bay_budget
    pose = GraspPose(*env._scene.target.center, action["corridor"])
    success, reason, _, energy = execute_grasp(env._scene, pose, env.config)
    env.elapsed += env.config.grasp_time
    env.grasps += 1
    env.status = "retrieved" if success else "aborted"
    info = dict(action="grasp", success=success, reason=reason, collision_energy=energy)
    env.events.append(dict(info,elapsed=env.elapsed))
    return None, 0., True, False, info



def run_group(seed, regime, count, suite, protocol, policies):
    noise, seg = SUITES[suite]
    env = PairedEnv(SimConfig(noise_scale=noise,seg_noise=seg),MODE[protocol])
    t0 = time.perf_counter_ns()
    obs, _ = env.reset(seed=seed,options={"regime":regime,"clutter_count":count})
    initial_ms = (time.perf_counter_ns()-t0)/1e6
    initial_signature = hashlib.sha256(obs["depth"].tobytes()+obs["segmentation"].tobytes()).hexdigest()
    results = []
    # Identical action prefixes have identical physics and random draws. Only
    # branch when actions diverge. Each policy owns its state and its timing.
    def advance(env, obs, entries):
        branches = defaultdict(list)
        actions = {}
        for name, policy, history in entries:
            start = time.perf_counter_ns()
            if isinstance(policy, GeometryOracle):
                action, trigger = policy.act(env,obs)
            else:
                action, trigger = policy.act(obs,env.belief)
            ms = (time.perf_counter_ns()-start)/1e6
            key = (isinstance(policy,GeometryOracle) and action["action"]=="grasp",
                   json.dumps(action,sort_keys=True))
            actions[key] = action
            branches[key].append((name,policy,history,trigger,ms))
        for j,(key,members) in enumerate(branches.items()):
            branch = env if j == len(branches)-1 else copy.deepcopy(env)
            action = actions[key]
            start = time.perf_counter_ns()
            step = oracle_grasp(branch,action) if key[0] else branch.step(action)
            nxt, _, terminal, truncated, info = step
            sim_ms = (time.perf_counter_ns()-start)/1e6
            active = []
            for name,policy,history,trigger,ms in members:
                event = dict(action,trigger=trigger,policy_ms=ms,step_ms=sim_ms,
                             elapsed=round(branch.elapsed,5),views=branch.views)
                for field in ("wasted","reason","contact"):
                    if field in info:
                        event[field] = info[field]
                new_history = history + [event]
                if terminal or truncated:
                    diag = branch.diagnostics()
                    assert diag["regime"] == regime
                    results.append(dict(seed=seed,regime=regime,suite=suite,protocol=protocol,
                        method=name,clutter=count,initial_frame_sha256=initial_signature,
                        initial_obs_ms=initial_ms,events=new_history,**{k:v for k,v in diag.items() if k!="regime"}))
                else:
                    active.append((name,policy,new_history))
            if active:
                advance(branch,nxt,active)
    advance(env,obs,[(name,policy,[]) for name,policy in policies])
    return results


def candidates():
    for m in ("vol","aff","collision"):
        for threshold in HITS_GRID if m == "collision" else GAIN_GRID:
            for q in QUALITY_GRID:
                yield m, threshold, q


def dev_job(seed):
    assert seed in DEV
    out = []
    for regime in "DVB":
        count = int(np.random.default_rng(seed).integers(2,6))
        policies = [(f"{m}/{v}/{q}", Policy(m,"A",v,q)) for m,v,q in candidates()]
        for row in run_group(seed,regime,count,"nominal","A",policies):
            out.append((row["method"],row["status"]=="retrieved",row["elapsed"],
                        row["status"]=="aborted" and regime=="V",row["views"]))
    return out


def calibrate(results):
    summary = defaultdict(list)
    for batch in results:
        for tag,*values in batch:
            summary[tag].append(values)
    grid, selected = {}, {}
    for method in ("vol","aff","collision"):
        grid[method] = []
        for m,v,q in candidates():
            if m != method:
                continue
            rows = np.array(summary[f"{m}/{v}/{q}"])
            assert len(rows) == 90
            success,elapsed,false_aborts,views = rows.sum(axis=0)
            grid[method].append(dict(threshold=v,quality=q,retrieved=int(success),
                                     elapsed_sum_s=round(elapsed,6),false_abort_v=int(false_aborts),
                                     mean_views=views/len(rows)))
        selected[method] = min(grid[method], key=lambda x:(-x["retrieved"],x["elapsed_sum_s"],
                                    x["false_abort_v"],-x["quality"],x["threshold"]))
    return dict(seed_range=[DEV.start,DEV.stop-1],regimes=list("DVB"),scenes=90,
                objective="Nominal Protocol A: maximize extractions, minimize total time, then V aborts, prefer higher grasp quality then lower stop threshold; freeze for both protocols and all suites.",
                gain_units="fraction of best remaining gain on first observation of each observation phase",
                grid=grid, selected=selected)


def test_job(item):
    seed, selection = item
    is_ood = seed in OOD
    assert is_ood or seed in MAIN
    count = int(np.random.default_rng(seed).integers(5,8) if is_ood
                else np.random.default_rng(seed).integers(2,6))
    rows = []
    for regime in "DVB":
        for suite in (("ood",) if is_ood else ("nominal","exact","double_depth","semantic")):
            for protocol,methods in METHODS.items():
                policies = []
                for m in methods:
                    pars = selection.get(m,{})
                    pol = (GeometryOracle(protocol) if m=="oracle" else
                           Policy(m,protocol,pars.get("threshold",0.),pars.get("quality",.9)))
                    policies.append((m,pol))
                rows.extend(run_group(seed,regime,count,suite,protocol,policies))
    return rows


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def execute(output, workers):
    assert 1 <= workers <= 2 and set(DEV).isdisjoint(MAIN) and set(MAIN).isdisjoint(OOD) and set(DEV).isdisjoint(OOD)
    assert all(os.environ[k]=="1" for k in THREAD_VARS)
    start = time.time()
    provenance = dict(host=platform.node(),platform=platform.platform(),python=sys.version,
        executable=sys.executable,numpy=np.__version__,workers=workers,threads={k:os.environ[k] for k in THREAD_VARS},
        nice=os.nice(0),started_unix=start,sim_config=asdict(SimConfig()), suites=SUITES,
        main_seeds=[MAIN.start,MAIN.stop-1],ood_seeds=[OOD.start,OOD.stop-1],
        main_clutter="default_rng(seed).integers(2,6)",ood_clutter="default_rng(seed).integers(5,8)",
        code_sha256={p.name:digest(p) for p in [*sorted((CODE/"coral").glob("*.py")),
                          Path(__file__),Path(__file__).with_name("layer1_baselines.py")]})
    assert provenance["nice"]>=10, "Launch remote production with nice -n 10"
    with mp.get_context("fork").Pool(workers) as pool:
        cal = calibrate(pool.imap_unordered(dev_job, DEV, chunksize=1))
        print("Calibration frozen",cal["selected"],flush=True)
        data = dict(provenance=provenance,calibration=cal,episodes=[])
        with output.open("w") as f:
            json.dump(dict(provenance=provenance,calibration=cal,phase="calibrated"),f)
        jobs = ((s,cal["selected"]) for s in (*MAIN,*OOD))
        for i,rows in enumerate(pool.imap_unordered(test_job,jobs,chunksize=1),1):
            data["episodes"].extend(rows)
            if i==1 or i%5==0:
                print(f"Evaluated {i}/150 seeds; {len(data['episodes'])} episodes; {time.time()-start:.0f}s",flush=True)
    provenance["execution_seconds"] = time.time()-start
    data["episodes"].sort(key=lambda x:(x["suite"],x["protocol"],x["seed"],x["regime"],x["method"]))
    with output.open("w") as f:
        json.dump(data,f,separators=(",",":"),allow_nan=False)
    print("Remote simulation complete",len(data["episodes"]),flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command",choices=("run","finalize","report","smoke"))
    parser.add_argument("--output",type=Path)
    parser.add_argument("--summary",type=Path)
    parser.add_argument("--workers",type=int,choices=(1,2),default=2)
    args = parser.parse_args()
    if args.command=="smoke":
        for typ in ("A","B"):
            policies = [(m,GeometryOracle(typ) if m=="oracle" else Policy(m,typ,6 if m=="collision" else .15)) for m in METHODS[typ]]
            for r in "DVB":
                print(typ,r,[(x["method"],x["status"],x["views"],x["clears"])
                    for x in run_group(1800000,r,3,"nominal",typ,copy.deepcopy(policies))],flush=True)
    elif args.command=="run":
        execute(args.output,args.workers)
    elif args.command=="finalize":
        finalize(args.output)
    else:
        report(args.output,args.summary)


def enrich(row):
    events = row["events"]
    for event in events:
        event["executed"] = event.get("reason") != "budget"
    first_clear = next((j for j,e in enumerate(events) if e["action"]=="clear"),len(events))
    search_views = sum(e["action"]=="observe" for e in events[:first_clear])
    early = (row["status"]=="aborted" and row["views"]<13 and row["elapsed"]+1.6<=30.00001
             and row["grasps"]==0 and events[-1]["trigger"]!="search_budget")
    row.update(success=int(row["status"]=="retrieved"), preclear_views=search_views,
               false_abort=int(row["status"]=="aborted" and row["clears"]==0),
               premature_clear=int(row["clears"]>0), unnecessary_clear=int(row["clears"]>0),
               early_abort=int(early), early_abort_no_clear=int(early and row["clears"]==0), premature_or_abort=int(row["clears"]>0 or row["status"]=="aborted"))
    return row


def moments(values):
    x = np.asarray(values,dtype=float)
    return dict(mean=float(x.mean()),sd=float(x.std(ddof=1)) if len(x)>1 else 0.)


def percent(records, key):
    return 100*sum(r[key] for r in records)/len(records) if records else None


def summarize(rows):
    out = {}
    for group in ("all","D","V","B"):
        subset = [r for r in rows if group=="all" or r["regime"]==group]
        vs = [r for r in subset if r["regime"]=="V"]
        bs = [r for r in subset if r["regime"]=="B"]
        dvs = [r for r in subset if r["regime"] in "DV"]
        timings = [e["policy_ms"] for r in subset for e in r["events"]]
        steps = [e["policy_ms"]+e["step_ms"] for r in subset for e in r["events"]]
        out[group] = dict(n=len(subset),successes=sum(r["success"] for r in subset),
            success_pct=percent(subset,"success"),time_s=moments([r["elapsed"] for r in subset]),
            views=moments([r["views"] for r in subset]), clears=moments([r["clears"] for r in subset]),
            disturbance=moments([r["disturbance"] for r in subset]),policy_ms=moments(timings),
            policy_ms_p50=float(np.median(timings)),policy_ms_p95=float(np.quantile(timings,.95)),
            decision_plus_step_ms=moments(steps),actions=len(timings),
            v_abort_no_clear_pct=percent(vs,"false_abort"),v_early_abort_no_clear_pct=percent(vs,"early_abort_no_clear"),
            v_premature_clear_pct=percent(vs,"premature_clear"),
            v_abort_or_clear_pct=percent(vs,"premature_or_abort"), b_true_early_abort_pct=percent(bs,"early_abort"),
            unnecessary_dv_clear_pct=percent(dvs,"unnecessary_clear"),
            b_preclear_views=moments([r["preclear_views"] for r in bs]) if bs else None,
            b_unchanged_views=moments([r["wasted_views"] for r in bs]) if bs else None)
    return out


def signed_rank(differences):
    # Exact conditional sign-permutation distribution, with midranks for ties;
    # ranks doubled to keep the probability generating function on an integer lattice.
    d = np.round(differences,10)
    d = d[d!=0]
    if not len(d):
        return 0., 1., 0
    _, inv, counts = np.unique(abs(d),return_inverse=True,return_counts=True)
    ranks = (2*np.cumsum(counts)-counts+1)[inv]
    pos = int(ranks[d>0].sum())
    threshold = min(pos,int(ranks.sum())-pos)
    counts_by_sum = np.zeros(threshold+1)
    counts_by_sum[0] = 1.
    for rank in ranks:
        if rank <= threshold:
            counts_by_sum[rank:] += counts_by_sum[:-rank]
    prob = min(1.,math.ldexp(float(counts_by_sum.sum()),1-len(d)))
    return threshold/2, prob, len(d)


def mcnemar(ours, other):
    wins, losses = int(np.sum(ours>other)), int(np.sum(ours<other))
    n = wins+losses
    tail = sum(math.comb(n,i) for i in range(min(wins,losses)+1))
    return dict(wins=wins, losses=losses, p=min(1., math.ldexp(float(tail),1-n)))


def holm(records):
    ordered = sorted(records,key=lambda r:r["p"])
    last = 0.
    for i,record in enumerate(ordered):
        last = max(last,min(1.,(len(ordered)-i)*record["p"]))
        record["p_holm"] = last


def comparisons(rows_by_method, protocol, suite):
    result = {}
    for group_index, group in enumerate(("all","D","V","B")):
        def order(records):
            return sorted([r for r in records if group=="all" or r["regime"]==group],
                          key=lambda r:(r["seed"],"DVB".index(r["regime"])))
        coral = order(rows_by_method["coral"])
        regimes_per_seed = 3 if group=="all" else 1
        nseeds = len(coral)//regimes_per_seed
        rng = np.random.default_rng(np.random.SeedSequence(
            [580011,list(SUITES).index(suite),ord(protocol),group_index]))
        indices = rng.integers(0,nseeds,size=(BOOT,nseeds))
        table = {}
        for name,rows in rows_by_method.items():
            if name == "coral":
                continue
            other = order(rows)
            assert [(r["seed"],r["regime"]) for r in coral]==[(r["seed"],r["regime"]) for r in other]
            table[name] = {}
            for metric in ("success","views","elapsed","disturbance"):
                a = np.array([r[metric] for r in coral],float)
                b = np.array([r[metric] for r in other],float)
                d = a-b
                if metric=="success":
                    stat = mcnemar(a,b)
                    d *= 100
                else:
                    w,p,n = signed_rank(d)
                    stat = dict(W=w,p=p,n_nonzero=n)
                by_seed = d.reshape(nseeds,regimes_per_seed).mean(axis=1)
                low,high = np.quantile(by_seed[indices].mean(axis=1),[.025,.975])
                sd = d.std(ddof=1)
                dz = float(d.mean()/sd) if sd>1e-12 else (
                    0. if abs(d.mean())<1e-12 else ("+inf" if d.mean()>0 else "-inf"))
                table[name][metric] = dict(stat,delta=float(d.mean()),ci95=[float(low),float(high)],
                                            d_z=dz,n=len(coral),seed_clusters=nseeds)
        for metric in ("success","views","elapsed","disturbance"):
            holm([record[metric] for record in table.values()])
        result[group] = table
    return result


def validate(data):
    rows = data["episodes"]
    vfile = (CODE.parent/"evidence/experiments/sim_verification.json")
    verification = json.loads(vfile.read_text())
    verified = {(r["seed"],r["regime"]):r["clutter"] for r in verification["heldout"]["per_scene"]}
    assert len(verified)==300 and verification["heldout"]["matched_frontal_depth_and_semantics_pairs"]==100
    assert data["calibration"]["seed_range"]==[1800000,1800029]
    lookup = {}
    matched = defaultdict(dict)
    for r in rows:
        s,p,m,seed,reg = (r[k] for k in ("suite","protocol","method","seed","regime"))
        key = s,p,m,seed,reg
        assert key not in lookup and m in METHODS[p] and reg in "DVB"
        lookup[key] = r
        assert seed in (OOD if s=="ood" else MAIN)
        assert (r["clutter"] in (5,6,7) if s=="ood" else verified[seed,reg]==r["clutter"])
        views,clears,grasps = (sum(e["action"]==x and e["executed"] for e in r["events"]) for x in ("observe","clear","grasp"))
        assert (views+1,clears,grasps)==(r["views"],r["clears"],r["grasps"])
        assert r["views"]<=13 and r["elapsed"]<=30.00001 and (p=="B" or not clears)
        assert math.isclose(1.6*views+4*clears+3*grasps,r["elapsed"],abs_tol=1e-6)
        assert r["status"]!="active" and r["disturbance"]>=0
        if r["success"]:
            assert r["events"][-1]["reason"]=="retrieved"
        latest = matched[s,seed].setdefault(reg,r["initial_frame_sha256"])
        assert latest == r["initial_frame_sha256"]
    for s in SUITES:
        for seed in (OOD if s=="ood" else MAIN):
            assert matched[s,seed]["V"]==matched[s,seed]["B"]
            for p,methods in METHODS.items():
                for m in methods:
                    for reg in "DVB":
                        assert (s,p,m,seed,reg) in lookup
    assert len(lookup)==(4*300+150)*sum(map(len,METHODS.values()))
    import ast
    online = Path(__file__).with_name("layer1_baselines.py")
    attrs = {node.attr for node in ast.walk(ast.parse(online.read_text())) if isinstance(node,ast.Attribute)}
    assert attrs.isdisjoint({"_scene","diagnostics","regime","sensor_seed","rng","events"})
    return dict(episodes=len(rows),regime_matched_frame_pairs=sum(len(OOD) if s=="ood" else len(MAIN) for s in SUITES),
                sim_verification_sha256=digest(vfile),main_scene_labels_and_counts_checked=300,
                split_disjoint=True,all_method_initial_frames_identical=True,all_action_ledgers_reconciled=True,
                no_forbidden_online_attribute_names=True,online_call="policy.act(obs,env.belief)",
                calibration_frozen_before_test=True,bootstrap_resamples=BOOT)


def finalize(output):
    data = json.loads(output.read_text())
    for row in data["episodes"]:
        enrich(row)
    data["audit"] = validate(data)
    books = defaultdict(lambda:defaultdict(lambda:defaultdict(list)))
    for row in data["episodes"]:
        books[row["suite"]][row["protocol"]][row["method"]].append(row)
    data["summary"], data["paired_tests"] = {}, {}
    for s in SUITES:
        data["summary"][s],data["paired_tests"][s] = {},{}
        for p in METHODS:
            groups = books[s][p]
            data["summary"][s][p] = {m:summarize(groups[m]) for m in METHODS[p]}
            data["paired_tests"][s][p] = comparisons(groups,p,s)
    source = Path(__file__).read_text()
    before = source.split("def enrich(row):",1)[0]
    guard = source.rsplit('if __name__=="__main__":',1)[-1]
    sim_hash = hashlib.sha256((before+'if __name__=="__main__":'+guard).encode()).hexdigest()
    full_hash = digest(Path(__file__))
    assert data["provenance"]["code_sha256"][Path(__file__).name] in (sim_hash, full_hash)
    data["provenance"]["analysis_script_sha256"] = full_hash
    data["provenance"]["simulation_source_without_analysis_sha256"] = sim_hash
    with output.open("w") as f:
        json.dump(data,f,separators=(",",":"),allow_nan=False)
    print("Validated simulation and paired inference",data["audit"],flush=True)


def readable_number(value, places=2):
    if value is None:
        return "—"
    if isinstance(value,str):
        return value
    return f"{value:.{places}f}"


def ptext(p):
    return f"{p:.3e}" if 0 < p < .001 else f"{p:.5f}".rstrip("0").rstrip(".") or "0"


def mean_sd(record):
    return f"{record['mean']:.2f} ± {record['sd']:.2f}" if record else "—"


def report(output, target):
    data = json.loads(output.read_text())
    audit, prov = data["audit"], data["provenance"]
    summary = data["summary"]
    stats = data["paired_tests"]
    cal = data["calibration"]["selected"]
    lines = ["# Layer 1 · 单货格 3D 遮挡目标取出实验", ""]
    def add(*parts):
        lines.extend(parts)
    def table(header, rows):
        add("| "+" | ".join(header)+" |","| "+" | ".join(["---"]*len(header))+" |")
        for row in rows:
            add("| "+" | ".join(str(x) for x in row)+" |")
        add("")
    nb = summary["nominal"]["B"]
    na = summary["nominal"]["A"]
    ca, cb = na["coral"], nb["coral"]
    strongest = max((m for m in METHODS["B"] if m not in ("coral","oracle")),
                    key=lambda m:nb[m]["all"]["success_pct"])
    comparison = stats["nominal"]["B"]["all"][strongest]["success"]
    sig = "达到 0.05 显著性阈值" if comparison["p_holm"]<.05 else "未达到 0.05 显著性阈值"
    add("## 主要结果","",
        f"在相同的 300 个名义噪声场景上，只允许观察和抓取时，CORAL-Single 取出 {ca['all']['successes']}/300 个目标，其中 V 为 {ca['V']['successes']}/100。它在 B 上平均增加 {ca['B']['b_preclear_views']['mean']:.2f} 次观察，提前终止率为 {ca['B']['b_true_early_abort_pct']:.1f}%。B 在本协议下没有可行的直接取出路径，取出率的理论上限为 200/300。","",
        f"允许清障时，CORAL-Single 取出 {cb['all']['successes']}/300 个目标，B 为 {cb['B']['successes']}/100。在线基线中名义总体取出率最高的是 {NAMES[strongest]}（{nb[strongest]['all']['successes']}/300）。两者取出率之差为 {comparison['delta']:+.2f} 个百分点，95% 配对种子自助区间 [{comparison['ci95'][0]:.2f}, {comparison['ci95'][1]:.2f}]，Holm 校正 p={ptext(comparison['p_holm'])}，{sig}。此处按同一张表的总体取出率描述基线。","",
        f"CORAL 的 D+V 清障率为 {cb['all']['unnecessary_dv_clear_pct']:.1f}%，每场平均扰动为 {cb['all']['disturbance']['mean']:.2f}。其在 2× 深度噪声、5% 语义标签扰动和 OOD 高杂乱条件下的交互取出率分别为 {summary['double_depth']['B']['coral']['all']['success_pct']:.1f}%、{summary['semantic']['B']['coral']['all']['success_pct']:.1f}% 和 {summary['ood']['B']['coral']['all']['success_pct']:.1f}%。","",
        "## 名义噪声结果","",
        "表中取出率分母包括终止、超时和物理动作失败的场景。视图数包含免费初始正视图。表中 ± 表示样本标准差。","")
    check = stats["nominal"]["A"]["all"]["collision"]["success"]
    add(f"只观察时，简单碰撞检查已取出 {na['collision']['all']['successes']}/300 个目标。两种方法仅有 {check['wins']+check['losses']} 个场景结果不同，取出率差 {check['delta']:+.2f} 个百分点，95% CI [{check['ci95'][0]:.2f}, {check['ci95'][1]:.2f}]，Holm p={ptext(check['p_holm'])}。两者总体平均时间均为 {ca['all']['time_s']['mean']:.2f} s。名义实验中，可辨别的主要取出率差异出现在允许清障的协议。","")
    for p in METHODS:
        add(f"### 协议 {p} 总览","")
        rows = []
        for name in METHODS[p]:
            group = summary["nominal"][p][name]
            a = group["all"]
            rows.append([NAMES[name],f"{a['successes']}/{a['n']} ({a['success_pct']:.1f}%)",
                         *[f"{group[r]['success_pct']:.1f}" for r in "DVB"],
                         mean_sd(a["time_s"]),mean_sd(a["views"]),mean_sd(a["clears"]),
                         mean_sd(a["disturbance"])])
        table(["方法","总体取出","D %","V %","B %","时间 s","视图数","清障次数","物理扰动"],rows)
    add("### 停止、清障与延迟","",
        "B 无效探索指清障前除初始帧外的所有视图。即使新视图改善对阻挡物的判断，这些视图也无法直接打开物理通路。另列的 B 零更新视图采用仿真器的严格判据，指此次观察后所有走廊的证实、阻塞、未知计数完全相同，统计全回合。","","")
    table(["协议","方法","V 未清障放弃 %","V 严格提前放弃 %","V 清障 %","V 放弃或清障 %","B 提前停止 %（A）",
           "D+V 清障 %（B）","B 无效探索","B 零更新视图","策略耗时 ms 均值 / P95","策略+环境步 ms 均值"],
          ([p,NAMES[m],*[readable_number(a[k],1) for k in ("v_abort_no_clear_pct","v_early_abort_no_clear_pct","v_premature_clear_pct","v_abort_or_clear_pct")],
            readable_number(a["b_true_early_abort_pct"] if p=="A" else None,1),
            readable_number(a["unnecessary_dv_clear_pct"] if p=="B" else None,1),
            mean_sd(a["b_preclear_views"]),mean_sd(a["b_unchanged_views"]),
            f"{a['policy_ms']['mean']:.3f} / {a['policy_ms_p95']:.3f}",f"{a['decision_plus_step_ms']['mean']:.3f}"]
           for p in METHODS for m in METHODS[p] for a in [summary["nominal"][p][m]["all"]]))
    add("## 协议、数据及复现","","- A 允许观察、抓取与终止。B 另允许有限行程推移。两协议均使用 1.6 s/观察、4.0 s/清障、3.0 s/抓取、30 s/场、13 帧（含初始帧）。每次成功均须通过相同的连续几何、双指闭合、抬升及带物退出检查。",
        "- D 初始具备直接抓取路径，V 的初始不确定性可由换视角消解，B 的全部初始抓取路径被物理遮挡。主集为 1900000–1900099 的 D/V/B 三联组。OOD 为 2100000–2100049 的三联组，每个种子通过 default_rng(seed).integers(5,8) 固定 5、6 或 7 个杂物，新增杂物按既有生成器放置在货格后部。",
        "- 观察随机数由场景种子、视角和已执行清障次数共同决定，所有在线方法与两个协议共享同一传感机制。exact 关闭深度、丢点与语义噪声。nominal、double_depth、semantic、ood 均固定边缘丢点率 3%。double_depth 将轴向标准差翻倍，实验包装器抵消现有 render 同时倍增边缘丢点率的行为。semantic 单独在名义深度下对 5% 的有效障碍/目标像素随机互换标签。",
        "- 初始只接受传感观测的策略通过 act(obs, belief) 调用，没有种子、工况、真值几何、未访问视图或 diagnostics 输入。只有 Oracle 可用完整几何规划，评估器在终止后读取诊断。不同策略间共用完全相同的物理动作前缀，发生分歧时复制完整状态，包含各自的传感随机状态。每个策略具有独立的动作历史。",
        "- 协议 A 的体素与目标表面基线分别选择第 1 与第 2 个零基增益列，达到证实或校准生存概率阈值即抓取，低增益即停止。简单碰撞检查在当前深度帧的三个近正面进路上统计不同障碍体素数，取中位数。它以体素增益换视角。CORAL 选第 0 列 CDG，证实后抓取，闭合后在 A 放弃，在 B 优先执行走廊归因的推移。",
        "- B 的两种 NBV 在低增益或可用搜索预算耗尽后推移最近的已观察障碍。所有允许后备清障的策略保留一次清障、一次验证观察、一次抓取的时间和验证视图名额。当目标未定位或无可用推移表面时，策略可继续观察。CORAL 在无法归因时回退至最近障碍。相同状态下失败过的抓取候选在下次清障前不重复尝试。",
        "- Static 在初始正视图拟合到的目标中心上仅试一次正面方向抓取。两种 Push-First 在未证实时立即推移。Front-Most 取最靠前的可见障碍，Lateral 对可见障碍及左右推移计算预期的目标位置支持域缩减。推后重取一帧，必要时追加一次以目标表面为目标的验证观察。协议 B 独立列出两种推移，故包含 8 行。",
        "- Oracle 以真实目标中心执行同一抓取物理函数。正面进路可行时直接抓取，只有侧向进路或刚执行过清障时收费采集一帧再抓取。Oracle 依据完备几何选择预计能看到最多目标像素的相机，验证帧不附加部分观测证实阈值。B 可在每个物体的低位中心接触点向四个方向推移，按深度优先级依次搜索一推、二推的可解路径，要求目标稳定。此最少推数基于上述离散动作库。","",
        "Breyer 等原法在目标相关区域计算信息增益，并有抓取稳定性及低增益终止判断。本实验按统一接口用体素增益和抓取生存概率实现其观察、抓取与停止逻辑。ACE-NBV 原法预测未观测视角的抓取质量，这里按指定接口以目标表面可见增益近似。LAX-RAY 原法学习位置支持分布，这里以未知柱、已观测轮廓投影及目标位置先验估算。各数值对应这些机制适配版本。原论文及项目审计说明了实现差异。[Breyer 等](https://arxiv.org/abs/2207.10543) · [ACE-NBV](https://proceedings.mlr.press/v229/zhang23i.html) · [LAX-RAY](https://goldberg.berkeley.edu/pubs/2021-IROS-LAX-RAY-raven-submitted.pdf) · [本地审计](../audits/novelty_and_citation_audit.md)","",
        "### 开发集校准","",
        "在 1800000–1800029 的 D/V/B 共 90 个场景用名义噪声执行协议 A。按开发集优先最大化实际取出数、最小化总耗时，再按较少 V 放弃、较高抓取质量阈值及较低停止阈值破平。增益阈值是观察阶段初始最大增益的比例。碰撞阈值以不同障碍体素个数计。所有协议及压力条件均沿用同一组冻结阈值。","")
    table(["基线","增益比例 / 障碍数","抓取生存阈值","开发集取出数","开发集总时间 s"],
          ([NAMES[m],v["threshold"],v["quality"],f"{v['retrieved']}/90",f"{v['elapsed_sum_s']:.1f}"] for m,v in cal.items()))
    add("### 统计口径","",
        f"- 每个比较均以 CORAL 减对应基线。有符号差值及置信区间采用同种子配对。总体区间将同种子的 D/V/B 三联组整体有放回抽取，分工况时每个种子只含一个场景，均使用 {BOOT:,} 次重采样。成功率差单位为百分点。",
        "- 成功率采用双侧精确 McNemar 检验，表内不一致数依次为仅 CORAL 成功 / 仅基线成功。时间、视图与扰动采用双侧 Wilcoxon 符号秩检验，零差对舍弃，相同绝对差取平均秩，按独立符号翻转的条件精确分布计算 p。W 为较小秩和。每个套件、协议、工况和指标内对全部基线（含 Oracle）做 Holm 校正。总体场景级检验按用户指定以每个场景为一对。三联组间相关性由种子级区间体现。",
        "- 连续指标附配对 Cohen’s d_z（均值差除以差值的样本标准差）。若所有差值为零，显示 0。非零常数差的标准差为零，显示带符号的无穷。",
        "- V 未清障放弃记录无清障且退出，V 提前清障记录曾清障。D+V 清障率以 D 与 V 合并为分母。B 真提前停止要求未尝试失败抓取、视图尚未用尽、剩余时间可再观察且终止原因不是搜索预算。V 严格提前放弃沿用此判据并要求尚未清障。所有放弃仍计取出失败。",
        "- 扰动为各物体累计位移除以 5 cm，加目标受扰和倾倒惩罚。策略决策延迟在远端用单调时钟逐动作测量，含在线决策、排序或 Oracle 规划。仿真器在生成公共观测时已计算走廊、增益及闭合归因。另列策略与环境步耗时之和，含下一帧及推移/抓取仿真。共享动作分支共用同一环境步测量。Oracle 在终末取出后直接结束，末步没有下一策略观测。初始生成与首次观察时间逐场保存在 JSON。","",
        "## CORAL 压力与失败诊断","",
        "表中计数均以此工况下的总场景数为分母。V 或 D 的闭合触发提示相对于初始可行性的误判，仅统计首次清障之前的闭合动作。B 未接触指至少发出一次未接触指令。倾倒、提取碰撞等原因来自物理步回执。","")
    def preclosure(r):
        for e in r["events"]:
            if e["trigger"]=="closure":
                return True
            if e["action"]=="clear":
                break
        return False
    failures = []
    for s in SUITES:
        for p in METHODS:
            for regime in "DVB":
                rs = [r for r in data["episodes"] if r["suite"]==s and r["protocol"]==p and r["regime"]==regime and r["method"]=="coral"]
                bad = [r for r in rs if not r["success"]]
                reasons = Counter((r["status"] if r["status"]!="aborted" else r["events"][-1]["trigger"]) for r in bad)
                physics = Counter(e["reason"] for r in bad for e in r["events"] if e["action"]=="grasp" and "reason" in e)
                failures.append([s,p,regime,len(rs),len(bad),sum(preclosure(r) for r in rs),
                                 sum(r["clears"]>0 for r in bad),
                                 sum(any(e.get("contact") is False for e in r["events"]) for r in bad),
                                 ", ".join(f"{k} × {v}" for k,v in sorted(reasons.items())) or "—",
                                 ", ".join(f"{k} × {v}" for k,v in sorted(physics.items())) or "—"])
    table(["套件","协议","工况","场景","未取出","初始可行性判断闭合","失败中曾清障","失败中曾未接触","终止原因（失败场景）","失败抓取回执（次数）"],failures)
    blocked = [r for r in data["episodes"] if r["suite"]=="nominal" and r["protocol"]=="B" and r["regime"]=="B"]
    oracle_clears = Counter(r["clears"] for r in blocked if r["method"]=="oracle")
    trigger_counts = Counter(next((e["trigger"] for e in r["events"] if e["action"]=="clear"),"no_clear")
                             for r in blocked if r["method"]=="coral")
    add(f"名义 B 工况的 100 个交互场景中，CORAL 的首次清障触发方式为 {dict(sorted(trigger_counts.items()))}。Oracle 实际清障次数分布为 {dict(sorted(oracle_clears.items()))}（键为推移次数，值为场景数）。","")
    by_method = {}
    for m in METHODS["B"]:
        rs = [r for r in blocked if r["method"]==m]
        by_method[m] = [sum(r["clears"]>0 for r in rs),
                        sum(any(e.get("contact") is True for e in r["events"]) for r in rs),
                        sum(r["grasps"]>0 for r in rs),sum(r["success"] for r in rs)]
    ncontact = "/".join(str(by_method[m][1]) for m in ("vol","aff","collision"))
    nattempt = "/".join(str(by_method[m][2]) for m in ("vol","aff","collision"))
    add(f"名义 B 工况的物理回执可以区分“推到了物体”和“随后能够抓取”。体素、目标表面及简单碰撞检查基线各有 {ncontact} 个场景记录接触，随后分别有 {nattempt} 个场景发出抓取。CORAL 有 {by_method['coral'][2]}/100 个场景发出抓取，其中 {by_method['coral'][3]} 个完成取出。这个差异涉及清障目标、推移方向与随后验证的组合，当前比较不能单独估计各模块的贡献。","")
    table(["完整协议 / 名义 B","曾清障场景","至少一次接触","曾执行抓取","物理取出"],
          ([NAMES[m],*counts] for m,counts in by_method.items()))
    def coral_rows(suite, regime):
        return [r for r in data["episodes"] if r["suite"]==suite and r["protocol"]=="B" and
                r["method"]=="coral" and r["regime"]==regime]
    def initial_closures(records):
        return sum(preclosure(r) for r in records)
    ds = [summary["double_depth"]["B"]["coral"][r]["successes"] for r in "DVB"]
    capture_failures = sum(any(e.get("reason")=="outside_antipodal_capture" for e in r["events"])
                           for r in coral_rows("double_depth","D") if not r["success"])
    semantic = summary["semantic"]["B"]["coral"]
    ood = summary["ood"]["B"]["coral"]
    vtips = sum(r["status"]=="unstable_contact" for r in coral_rows("ood","V"))
    btips = sum(r["status"]=="unstable_contact" for r in coral_rows("ood","B"))
    bbudget = sum(r["events"][-1]["trigger"]=="search_budget" and not r["success"] for r in coral_rows("ood","B"))
    add(f"2× 深度噪声下，交互协议的 D/V/B 分别取出 {ds[0]}、{ds[1]}、{ds[2]} 个。{capture_failures} 个 D 失败场景有抓取回执显示目标未落在双指捕获窗口内。V 有 {initial_closures(coral_rows('double_depth','V'))} 个初始可行场景触发闭合。5% 语义标签扰动下，V 与 B 分别取出 {semantic['V']['successes']}/100 和 {semantic['B']['successes']}/100，V 有 {initial_closures(coral_rows('semantic','V'))}/100 个场景在首次清障前触发闭合，说明这些场景的闭合判别对目标与障碍标签混淆敏感。","",
        f"OOD 中 CORAL 取出 {ood['all']['successes']}/{ood['all']['n']}。有 {vtips} 个 V 场景在推移时因接触失稳结束。B 有 {bbudget} 个场景因搜索预算终止，{btips} 个因接触失稳终止。OOD 杂物由既有生成器添加在后部。本结果只覆盖该受控杂乱度变化。","")
    for s in ("double_depth","semantic","ood"):
        for regime in "VB":
            bad = [r for r in data["episodes"] if r["suite"]==s and r["protocol"]=="B" and r["regime"]==regime and r["method"]=="coral" and not r["success"]]
            if bad:
                r = min(bad,key=lambda x:x["seed"])
                seq = " → ".join(f"{e['action']}({e.get('view',e.get('reason',e['trigger']))})" for e in r["events"])
                add(f"- {s} / B 协议 / {regime} 工况，首个未取出种子 {r['seed']}。{seq}。耗时 {r['elapsed']:.1f} s，扰动 {r['disturbance']:.2f}。")
    add("","## 分工况描述统计","",
        "每个套件列出全部方法、总体和 D/V/B 工况的样本数、成功率、耗时、视图数、清障与物理扰动。名义组以外的套件采用相同的统计口径。","")
    for s in SUITES:
        add(f"<details><summary>{s} · 分工况描述统计</summary>","")
        table(["协议","方法","工况","取出 / n","取出 %","时间 s","视图数","清障","物理扰动",
               "B 无效探索","B 零更新视图","V 未清障放弃 %","V 提前清障 %","B 提前停止 %（A）","D+V 清障 %（B）","策略延迟 ms"],
              ([p,NAMES[m],g,f"{a['successes']}/{a['n']}",f"{a['success_pct']:.2f}",*[mean_sd(a[k]) for k in ("time_s","views","clears","disturbance","b_preclear_views","b_unchanged_views")],
                readable_number(a["v_abort_no_clear_pct"]),readable_number(a["v_premature_clear_pct"]),
                readable_number(a["b_true_early_abort_pct"] if p=="A" else None),
                readable_number(a["unnecessary_dv_clear_pct"] if p=="B" else None),mean_sd(a["policy_ms"])]
               for p in METHODS for m in METHODS[p] for g,a in summary[s][p][m].items()))
        add("</details>","")
    add("## 逐基线配对检验","",
        "每行对应一个基线及一个指标。表内给出原始 p、同指标 Holm 校正 p、配对均差和 95% 种子自助区间。McNemar 行为仅 CORAL 成功 / 仅基线成功数。Wilcoxon 行给出 W 及非零差对数。","")
    for s in SUITES:
        for g in ("all","D","V","B"):
            add(f"<details{' open' if s=='nominal' and g=='all' else ''}><summary>{s} · {g} · 配对检验</summary>","")
            rows = []
            for p in METHODS:
                for m,tests in stats[s][p][g].items():
                    for metric,v in tests.items():
                        discord = f"{v['wins']} / {v['losses']}" if metric=="success" else f"{v['W']:g} (n={v['n_nonzero']})"
                        rows.append([p,NAMES[m],metric,v["n"],f"{v['delta']:+.3f}",
                                     f"[{v['ci95'][0]:.3f}, {v['ci95'][1]:.3f}]",discord,ptext(v["p"]),
                                     ptext(v["p_holm"]),readable_number(v["d_z"],3) if metric!="success" else "—"])
            table(["协议","基线","指标","配对数","均差","95% CI","不一致对 / W","p","Holm p","配对 d_z"],rows)
            add("</details>","")
    add("## 核验与运行记录","",
        f"在 {prov['host']} 上使用 {prov['workers']} 个单线程 worker，nice={prov['nice']}，Python {prov['python'].split()[0]}，NumPy {prov['numpy']}。校准及正式仿真耗时 {prov['execution_seconds']:.1f} s。所有 {audit['episodes']:,} 个正式回合均有终局和可复算的动作账本。复核了 300 个主集场景的种子、工况及障碍数，与 sim_verification 清单一致。跨套件共核对 {audit['regime_matched_frame_pairs']} 对 V/B 初始深度及语义逐字节相同，所有方法在同一场景上的初始观测哈希相等。未发现开发/测试种子交叠或在线策略读取完整几何。","",
        "JSON 包含源文件 SHA-256、主机环境、开发网格全部分数、每次动作及阈值触发原因、配对统计与审计结果。以下命令在已指定的远端工作目录中依次运行。报告使用 report 子命令在本机由回传 JSON 生成。","","```sh",
        "export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1",
        "nice -n 10 python3 experiments/run_layer1_single_bay.py run --workers 2 --output results/layer1_single_bay_results.json",
        "nice -n 10 python3 experiments/run_layer1_single_bay.py finalize --output results/layer1_single_bay_results.json",
        "```","")
    target.write_text("\n".join(lines),encoding="utf-8")


if __name__=="__main__":
    main()
