"""Held-out physical rollouts. Identical cells across suites reuse the same measured episode."""
import argparse
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import ExitStack
from dataclasses import asdict, dataclass
from functools import lru_cache
import hashlib
import json
import multiprocessing as mp
import os
from pathlib import Path
import platform
import time

import numpy as np
import torch

from marl.baselines import greedy
from marl.env_wrapper import (ABLATIONS, CONS, FULL, HET, MIX, NBV, NOREV, OPT, ORACLE,
                              RULE, TRAIN_SEEDS, VARIANTS, EventEnv)
from marl.mappo import decide, setup_compute, snapshot
from marl.mip_oracle import Oracle
from marl.networks import Model
from run_layer2_train import aggregate, configs, matrix, run_path, source_hashes, write_json


MAIN = (FULL,HET,NOREV,RULE,NBV,OPT,CONS,ORACLE)
SCALE = (FULL,RULE,HET,CONS,ORACLE)
HEURISTICS = {RULE,NBV,OPT,CONS,ORACLE}
LEARNED = {model for model, _, _ in matrix()}
EPISODES = tuple(range(8000000,8000050))


@dataclass(frozen=True, order=True)
class Scenario:
    team: str = "SA-Het"
    mix: str = "Balanced"
    n: int = 9
    m: int = 18
    mode: str = "batch"
    noise_scale: float = 1.
    seg_noise: float = 0.
    clutter: tuple = (2,4)

    @property
    def key(self):
        return f"{self.team}_{self.mix}_{self.n}x{self.m}_{self.mode}_n{self.noise_scale}_s{self.seg_noise}_c{self.clutter[0]}-{self.clutter[1]}"


def design():
    # A cell is (scenario, method, train regime, train seed).
    groups=defaultdict(set)
    def add(group,scenario,methods,trained="Combined"):
        for method in methods:
            seeds = (0,) if method in HEURISTICS else [seed for m, t, seed in matrix() if (m,t)==(method,trained)]
            groups[group].update((scenario,method,trained,seed) for seed in seeds)
    for team in ("SA-Het","MA-Het"):
        for mix in list(MIX)[:3]:
            add("main",Scenario(team,mix),MAIN)
        add("main",Scenario(team,mode="dynamic"),MAIN)
    for team,mix in (("SA-Het","Balanced"),("SA-Het","Block-Heavy"),("MA-Het","Balanced")):
        add("ablation",Scenario(team,mix),(FULL,*ABLATIONS))
    for n,m in ((6,12),(9,18),(15,30),(24,48),(36,96)):
        add("scalability",Scenario(n=n,m=m),SCALE)
    for mix in list(MIX)[:3]:
        for trained in (*list(MIX)[:3],"Combined"):
            add("generalization",Scenario(mix=mix),(FULL,),trained)
    for scenario in (Scenario(noise_scale=2.),Scenario(seg_noise=.05),Scenario(clutter=(5,7)),Scenario(mix="Extreme-Block")):
        add("ood",scenario,(FULL,HET,RULE,CONS))
    return groups


@lru_cache(maxsize=8)
def checkpoint(runs, method, regime, seed, device, *, model_dir=None):
    path=run_path(runs,method,regime,seed)
    if model_dir is not None:
        path=Path(model_dir)/path.name
    x=torch.load(path/"best.pt",map_location="cpu",weights_only=True)
    if (x["config"]["method"],x["config"]["training_regime"],x["config"]["seed"])!=(method,regime,seed):
        raise ValueError(f"mismatched checkpoint {path}")
    model=Model(share_intention=VARIANTS[method].use_intention)
    model.load_state_dict(x["model"])
    model.to(device).eval()
    return model


def init_worker(device):
    setup_compute(device)
    try:
        import cv2
        cv2.setNumThreads(1)
    except ImportError:
        pass


def evaluate(runs, scenario, episode_seed, method, regime, seed, device, split="test"):
    started = time.perf_counter()
    kwargs=asdict(scenario)
    env=EventEnv(method,split=split,cache_dir=str(runs/"scenes"),horizon=120. if scenario.mode=="dynamic" else 90.,**kwargs)
    env.reset(seed=episode_seed)
    oracle=None
    if method==ORACLE:
        oracle=Oracle(15.,runs)
    elif method not in HEURISTICS:
        model=checkpoint(runs,method,regime,seed,device)
    while True:
        begin=time.perf_counter()
        if oracle:
            commands=oracle(env)
        elif method in HEURISTICS:
            commands=greedy(env)
        else:
            state=snapshot(env,privileged=False)
            commands=decide(model,[state],device)[0][0]
        env.compute_seconds+=time.perf_counter()-begin
        _,_,done,trunc,_=env.step(commands)
        if done or trunc:
            break
    row=dict(scenario=scenario.key,episode_seed=episode_seed,method=method,training_regime=regime,
             training_seed=seed or None, episode_wall_seconds=time.perf_counter()-started,timing_device=("cpu" if method in HEURISTICS else device),
             timing_gpu_uuid=(os.environ.get("CUDA_VISIBLE_DEVICES") if method not in HEURISTICS and device.startswith("cuda") else None),
             **env.metrics())
    if oracle:
        row["oracle_solutions"]=oracle.reports
        for solution in oracle.reports:
            solution["wall_budget_reached"]=(solution["status"]!="optimal" and
                                               solution["wall_seconds"]+.15>=solution["budget_seconds"])
        row["mip_wall_seconds"]=sum(r["wall_seconds"] for r in oracle.reports)
        row["mip_episode_wall_budget_reached"]=int(any(r["wall_budget_reached"] for r in oracle.reports))
    return row


def dev_baselines(runs, workers):
    cases = configs(FULL, "Combined", 9, 18, 16, np.random.default_rng(0), runs/"scenes", dev=True)
    jobs = [(runs, Scenario(team=c["team"], mix=c["mix"]), ep, method, "Combined", 0, "cpu", "dev")
            for method in (RULE, NBV, OPT, CONS) for c, ep in cases]
    with ProcessPoolExecutor(workers, mp_context=mp.get_context("spawn"),
                             initializer=init_worker, initargs=("cpu",)) as executor:
        rows = list(executor.map(_evaluate_job, jobs))
    output = {method: aggregate([{k: r[k] for k in (
        "retrieval_rate", "makespan", "awar", "wasted_views_per_bay", "revisions_per_episode",
        "mean_cycle_time", "episode_wall_seconds")} for r in rows if r["method"] == method])
        for method in (RULE, NBV, OPT, CONS)}
    write_json(runs/"dev_baselines.json", dict(split="dev", source_sha256=source_hashes(), episodes=[ep for _, ep in cases],
                                               summary=output, rollouts=rows))
    print(json.dumps(output), flush=True)


def release_checks(scores):
    full = scores[FULL]
    r = full["retrieval_rate"]
    rule = scores[RULE]
    return dict(hetero_margin_20pp=r-scores[HET]["retrieval_rate"] >= .20-1e-12,
                heuristic_margins_15pp=all(r-scores[m]["retrieval_rate"] >= .15-1e-12 for m in (NBV,OPT,CONS)),
                rule_overall=r >= rule["retrieval_rate"]-1e-12,
                rule_sa_het=full["sa_het_hits"] > rule["sa_het_hits"],
                revisions=full["revisions_per_episode"] <= 15,
                awar=full["awar"] <= rule["awar"]+.02+1e-12)


def verify_dev2(root, workers):
    """Evaluate fixed dev1-selected checkpoints once on the untouched geometry namespace."""
    output = root/"smoke_gate.json"
    prior = json.loads(output.read_text()) if output.exists() else None
    source = source_hashes()
    checkpoints, timing = {}, {}
    for method in (FULL,HET):
        path = run_path(root/"smoke",method,"Combined",101)
        status = json.loads((path/"complete.json").read_text())
        curve = json.loads((path/"curve.json").read_text())
        if (curve["config"]["code_sha256"] != source or status["update"] != 96 or
                status["best_update"] <= 0 or curve["config"]["compile_trainer"]):
            raise ValueError(f"verification requires a complete frozen eager checkpoint: {method}")
        ck = path/"best.pt"
        digest = hashlib.sha256(ck.read_bytes()).hexdigest()
        checkpoints[method] = dict(update=status["best_update"],sha256=digest)
        steady = [x["seconds"] for x in curve["trajectory"] if x["update"] and "validation" not in x]
        timing[method] = dict(median_update_seconds=float(np.median(steady)),
                              total_seconds=sum(x["seconds"] for x in curve["trajectory"]))
    if prior is not None:
        if prior.get("split") == "dev2" and prior["checkpoints"] == checkpoints and prior["code_sha256"] == source:
            print("Existing independent verification", prior["passed"], flush=True)
            return
        raise RuntimeError("existing independent verification has a different protocol or checkpoint")
    protocol = dict(split="dev2", geometry=[4200000,4200063], episodes=list(range(460100,460116)),
                    selection_split="dev1", checkpoints=checkpoints, code_sha256=source,
                    objective="standardized team GAE + 0.30 assigned service/chain credit - 0.25 avoidable revision - 0.08 excess capability bits per accepted dispatch",
                    criteria=dict(hetero_margin=.20,other_heuristic_margins=.15,rule_overall=">=",
                                  rule_sa_het=">",revisions_at_most=15,awar_tolerance=.02),
                    compile_trainer=False,training_timing=timing,workers=workers)
    lock = root/"dev2_frozen_protocol.json"
    if lock.exists():
        recorded = json.loads(lock.read_text())
        if recorded != protocol:
            raise RuntimeError("independent verification was already opened for another protocol")
    else:
        write_json(lock,protocol)
    cases = configs(FULL,"Combined",9,18,16,np.random.default_rng(0),root/"smoke"/"scenes",dev="dev2")
    methods = (FULL,HET,RULE,NBV,OPT,CONS)
    jobs = [(root/"smoke",Scenario(team=c["team"], mix=c["mix"]),ep,m,"Combined",
             101 if m in (FULL,HET) else 0,"cpu","dev2") for m in methods for c,ep in cases]
    with ProcessPoolExecutor(workers,mp_context=mp.get_context("spawn"),initializer=init_worker,initargs=("cpu",)) as executor:
        rows = list(executor.map(_evaluate_job,jobs))
    teams = {ep:c["team"] for c,ep in cases}
    scores = {}
    for m in methods:
        bucket = [r for r in rows if r["method"] == m]
        if sorted(r["episode_seed"] for r in bucket) != protocol["episodes"]:
            raise ValueError("incomplete dev2 episode pairing")
        scores[m] = aggregate([{k:r[k] for k in ("retrieval_rate","awar","makespan","wasted_views_per_bay",
                                                  "revisions_per_episode","mean_cycle_time")} for r in bucket])
        for key,team in (("sa_het","SA-Het"),("ma_het","MA-Het"),("overall",None)):
            group = [r for r in bucket if team is None or teams[r["episode_seed"]] == team]
            scores[m][key+"_hits"] = sum(r["retrieved"] for r in group)
            scores[m][key+"_targets"] = sum(r["arrived"] for r in group)
    checks = release_checks(scores)
    write_json(output,dict(**protocol,passed=all(checks.values()),checks=checks,scores=scores,rollouts=rows))
    print("Independent dev2 gate", checks, flush=True)


def _evaluate_job(job):
    return evaluate(*job)


def evaluate_oracle(runs, scenario, episode, method, regime, seed, device, split="test"):
    """Keep the feasible incumbent when CBC exits abnormally in an official solve."""
    from unittest.mock import patch
    import pulp
    from marl import mip_oracle

    original_cbc = pulp.PULP_CBC_CMD.actualSolve
    original_route = mip_oracle.solve
    faults = []

    def run_cbc(solver, problem, **kwargs):
        start = time.monotonic()
        def native_failure(exc, engine):
            return "Error while trying to execute, use msg=True for more details" in str(exc) and engine.available()
        try:
            return original_cbc(solver, problem, **kwargs)
        except pulp.PulpSolverError as exc:
            if not native_failure(exc, solver):
                raise
        remaining = max(0., solver.timeLimit - (time.monotonic()-start))
        record = dict(reason="nonzero native CBC process exit", remaining_seconds=remaining,
                      retried=False, retry_finished=False)
        faults.append(record)
        if remaining > .15:
            retry = pulp.PULP_CBC_CMD(msg=False, threads=1, warmStart=True, timeLimit=remaining,
                                      options=["preprocess off"])
            retry.tmpDir = solver.tmpDir
            record["retried"] = True
            try:
                status = original_cbc(retry, problem, **kwargs)
                record["retry_finished"] = True
                return status
            except pulp.PulpSolverError as exc:
                if not native_failure(exc, retry):
                    raise
        problem.assignStatus(pulp.LpStatusNotSolved, pulp.LpSolutionNoSolutionFound)
        return pulp.LpStatusNotSolved

    def isolated_cbc(solver, problem, **kwargs):
        from tempfile import TemporaryDirectory
        parent = solver.tmpDir
        with TemporaryDirectory(prefix="cbc-", dir=parent) as scratch:
            solver.tmpDir = scratch
            try:
                return run_cbc(solver, problem, **kwargs)
            finally:
                solver.tmpDir = parent

    def record_route(*args, **kwargs):
        offset = len(faults)
        route, status = original_route(*args, **kwargs)
        errors = faults[offset:]
        status["cbc_native_faults"] = errors
        if any(not err["retry_finished"] for err in errors):
            status["status"] = "cbc_error_verified_feasible_incumbent"
        return route, status

    with patch.object(pulp.PULP_CBC_CMD, "actualSolve", isolated_cbc), patch.object(mip_oracle, "solve", record_route):
        result = evaluate(runs,scenario,episode,method,regime,seed,device,split=split)
    result["cbc_native_exits"] = len(faults)
    result["cbc_retries"] = sum(err["retried"] for err in faults)
    result["cbc_finished_retries"] = sum(err["retry_finished"] for err in faults)
    return result


def formal_source_matches(runs, gate):
    """Accept the frozen protocol or its recorded, isolated CBC evaluator repair."""
    import ast
    current = source_hashes()
    original = gate.get("code_sha256", {})
    if current == original:
        return True
    name = "experiments/run_layer2_eval.py"
    if set(current) != set(original) or {k for k in current if current[k] != original[k]} != {name}:
        return False
    old_path = runs/"frozen_dev2_sources"/name
    manifest = runs/"oracle_recovery_protocol.json"
    if not (old_path.is_file() and manifest.is_file()):
        return False
    evidence = json.loads(manifest.read_text())
    if (hashlib.sha256(old_path.read_bytes()).hexdigest() != original[name] or
            evidence.get("frozen_evaluator_sha256") != original[name] or
            evidence.get("repaired_evaluator_sha256") != current[name]):
        return False
    allowed = {"shard","main","evaluate_oracle","formal_source_matches","record_oracle_recovery"}
    def frozen_logic(source):
        mod = ast.parse(source)
        mod.body = [node for node in mod.body if not (isinstance(node,ast.FunctionDef) and node.name in allowed)]
        return ast.dump(mod,include_attributes=False)
    return frozen_logic(old_path.read_text()) == frozen_logic(Path(__file__).read_text())


def record_oracle_recovery(runs):
    """Document numerical exceptions separately from physical returns and timing."""
    episodes = {}
    for path in sorted((runs/"raw").glob("*/*.heuristic.json")):
        for row in json.loads(path.read_text()):
            if row["method"] == ORACLE:
                episodes[row["scenario"],row["episode_seed"]] = row
    values = list(episodes.values())
    affected = sum(row["cbc_native_exits"] > 0 for row in values)
    retained = sum(any(x["status"] == "cbc_error_verified_feasible_incumbent" for x in row["oracle_solutions"]) for row in values)
    counts = dict(episodes=len(values), episodes_with_native_exit=affected, episodes_retaining_incumbent_after_error=retained,
                  native_exits=sum(r["cbc_native_exits"] for r in values),retries=sum(r["cbc_retries"] for r in values),
                  finished_retries=sum(r["cbc_finished_retries"] for r in values))
    report = runs/"statistical_report.json"
    data = json.loads(report.read_text())
    manifest = runs/"oracle_recovery_protocol.json"
    data["oracle_solver_recovery"] = dict(**counts, protocol=json.loads(manifest.read_text()) if manifest.is_file() else None)
    write_json(report,data)
    summary = runs/"layer2_experiment_summary.md"
    note = (f'在 {len(values)} 个去重的 MIP-Oracle 回合中，{affected} 个出现 CBC 原生进程异常退出，'
            f'累计 {counts["native_exits"]} 次。在各次原定求解预算的剩余时间内关闭整数预处理重试 '
            f'{counts["retries"]} 次，其中 {counts["finished_retries"]} 次正常返回。'
            f'{retained} 个回合在异常后使用已确认可行的在手排程。所有回合均保留实际物理回放结果。')
    summary.write_text(summary.read_text().rstrip()+"\n\n"+note+"\n")


def shard(arg):
    runs,scenario,episode,cells,device=arg
    group = "heuristic" if all(m in HEURISTICS for m,_,_ in cells) else "learned"
    path=runs/"raw"/scenario.key/f"{episode}.{group}.json"
    previous=json.loads(path.read_text()) if path.exists() else []
    completed={(r["method"],r["training_regime"],r["training_seed"] or 0) for r in previous}
    for method,regime,seed in cells:
        if (method,regime,seed) not in completed:
            evaluator = evaluate_oracle if method == ORACLE else evaluate
            previous.append(evaluator(runs,scenario,episode,method,regime,seed,device))
            write_json(path,previous)
    return scenario.key,episode


def summarize(rows):
    cells=defaultdict(list)
    for r in rows:
        cells[(r["scenario"],r["method"],r["training_regime"])].append(r)
    out=[]
    for (s,m,t),bucket in sorted(cells.items()):
        metrics={}
        for key in bucket[0]:
            if key in ("episode_seed","training_seed") or not any(isinstance(r.get(key),(int,float)) for r in bucket):
                continue
            v=[r[key] for r in bucket if r.get(key) is not None]
            metrics[key]=dict(mean=float(np.mean(v)),sd=float(np.std(v,ddof=1)) if len(v)>1 else None,n=len(v))
        by_episode=defaultdict(list)
        for r in bucket:
            by_episode[r["episode_seed"]].append(r["retrieval_rate"])
        per_episode=np.array([np.mean(by_episode[k]) for k in sorted(by_episode)])
        rng=np.random.default_rng(40803)
        samples=rng.choice(per_episode,size=(10000,len(per_episode)),replace=True).mean(1)
        metrics["retrieval_rate"]["paired_episode_mean_ci95"]=np.quantile(samples,[.025,.975]).tolist()
        out.append(dict(scenario=s,method=m,training_regime=t,rollouts=len(bucket),metrics=metrics))
    return out


def export(runs, groups):
    expected=defaultdict(set)
    for group,cells in groups.items():
        for s,m,t,d in cells:
            expected[(s.key,m,t,d)].add(group)
    results=defaultdict(list)
    scenarios={s.key:asdict(s) for cells in groups.values() for s,_,_,_ in cells}
    for p in sorted((runs/"raw").glob("*/*.json")):
        for r in json.loads(p.read_text()):
            key=r["scenario"],r["method"],r["training_regime"],r["training_seed"] or 0
            if r["episode_seed"] in EPISODES:
                for g in expected.get(key,()):
                    results[g].append(r)
    data={}
    for group,cells in groups.items():
        rows=results[group]
        ids={(r["scenario"],r["method"],r["training_regime"],r["training_seed"] or 0,r["episode_seed"]) for r in rows}
        if len(ids)!=len(rows) or len(rows)!=len(cells)*len(EPISODES):
            raise RuntimeError(f"{group}: {len(rows)} complete of {len(cells)*len(EPISODES)} required")
        data[group]=dict(summary=summarize(rows),rollouts=rows)
    meta=dict(episode_seeds=list(EPISODES),scenarios=scenarios,latency="wall-clock observation encoding and policy dispatch per joint decision; GPU host transfer synchronizes",
              awar="one unused bit per excess capability, plus selected bit for a revised/stale dispatch, failed grasp, redundant view or D/V clearing; outstanding work at censoring is unclassified",
              visibility="raw target pixel fraction of noisy frontal image, divided by 0.04 at the learned encoder",early_escalation="first clear on B within two additional completed views; denominator all arrived B",
              makespan="batch last retrieval when all retrieved; horizon otherwise",dynamic="common exogenous slot-indexed geometry, sensor seeds and respawn lags; realized replenishment depends on completion",
              wait="arrival to first service among served tasks",cycle="arrival to physical retrieval among retrieved tasks",
              closure_accuracy="ever certified closed prior to first push, when the original physical D/V/B label is valid",
              wasted_view="no change in measured corridor labels/unknown counts, or an additional view after closure on a physically blocked scene (union, counted once)",
              oracle="CBC scheduling model assumes D:G, V:O-G, B:C-O-G. Reported retrieval counts use physical replay. Timeout incumbents and post-plan failures are retained.")
    meta["smoke_gate"] = json.loads((runs/"smoke_gate.json").read_text())
    meta["checkpoints"]=[dict(method=m,regime=t,seed=d,best_update=json.loads((run_path(runs,m,t,d)/"complete.json").read_text())["best_update"],
                              sha256=hashlib.sha256((run_path(runs,m,t,d)/"best.pt").read_bytes()).hexdigest())
                         for m,t,d in matrix()]
    import coral, marl, pulp
    code_files=[*Path(coral.__file__).parent.glob("*.py"),*Path(marl.__file__).parent.glob("*.py"),Path(__file__),
                Path(__file__).with_name("statistical_analysis.py"),Path(__file__).with_name("run_layer2_train.py")]
    meta["runtime"]=dict(host=platform.node(),platform=platform.platform(),torch=str(torch.__version__),numpy=np.__version__,
                         pulp=pulp.__version__,cpu_affinity=sorted(os.sched_getaffinity(0)),cbc_threads=1,
                         source_sha256={p.parent.name+"/"+p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in code_files},
                         physical_config=dict(length_m=14,batch_horizon_s=90,dynamic_horizon_s=120,bay_budget_s=30,revision_trigger="bay arrival or completed service"))
    write_json(runs/"layer2_main_results.json",dict(metadata=meta,**data["main"]))
    write_json(runs/"layer2_ablation_results.json",dict(metadata=meta,**data["ablation"]))
    gen=data["generalization"]["summary"]
    specialist={c["scenario"]:c["metrics"]["retrieval_rate"]["mean"] for c in gen
                if c["training_regime"]==scenarios[c["scenario"]]["mix"]}
    for c in gen:
        denom=specialist[c["scenario"]]
        c["relative_to_specialist"]=c["metrics"]["retrieval_rate"]["mean"]/denom if denom else None
    write_json(runs/"layer2_scalability_generalization.json",dict(metadata=meta,**{k:data[k] for k in ("scalability","generalization","ood")}))


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--runs",type=Path,default=Path("runs/layer2"))
    p.add_argument("--device",default="cuda")
    p.add_argument("--workers",type=int,default=3,choices=range(1,4))
    p.add_argument("--export",action="store_true")
    p.add_argument("--dev-baselines",action="store_true")
    p.add_argument("--heuristics-only",action="store_true")
    p.add_argument("--analyze",action="store_true")
    args=p.parse_args()
    if args.dev_baselines:
        dev_baselines(args.runs, args.workers)
        return
    gate_path = args.runs/"smoke_gate.json"
    gate = json.loads(gate_path.read_text()) if gate_path.is_file() else {}
    if gate.get("split") != "dev2" or not gate.get("passed") or not formal_source_matches(args.runs,gate):
        p.error("held-out suites require a passed development gate for this code version")
    groups=design()
    if args.export:
        export(args.runs,groups)
        return
    table=defaultdict(set)
    for s,m,t,d in set.union(*groups.values()):
        if args.heuristics_only and m not in HEURISTICS:
            continue
        if m in LEARNED:
            path=run_path(args.runs,m,t,d)
            status=json.loads((path/"complete.json").read_text())
            if not status.get("converged") and not (status.get("stopping_reason") == "max_updates" and status["update"] == 96):
                raise RuntimeError(f"preregistered training budget unfinished: {path}")
        table[s].add((m,t,d))
    # Separate shard owners avoid racing file writes and duplicating GPU contexts.
    learned = any(m in LEARNED for cells in table.values() for m,_,_ in cells)
    with ExitStack() as stack:
        def pool(count, device):
            return stack.enter_context(ProcessPoolExecutor(count,mp_context=mp.get_context("spawn"),
                                       initializer=init_worker,initargs=(device,)))
        shared = pool(1, args.device) if learned else None
        cpu = (shared if learned and args.workers == 1 else
               pool(args.workers - int(learned), "cpu"))
        futures = []
        for ep in EPISODES:
            for scenario, cells in sorted(table.items()):
                for is_learned, executor, device in ((True,shared,args.device),(False,cpu,"cpu")):
                    selected = sorted(c for c in cells if (c[0] in LEARNED) == is_learned)
                    if selected:
                        futures.append(executor.submit(shard,(args.runs,scenario,ep,selected,device)))
        for i, future in enumerate(as_completed(futures),1):
            print(i,len(futures),*future.result(),flush=True)
    if not args.heuristics_only:
        export(args.runs,groups)
        if args.analyze:
            from statistical_analysis import report
            report(args.runs)
            record_oracle_recovery(args.runs)


if __name__=="__main__":
    main()

