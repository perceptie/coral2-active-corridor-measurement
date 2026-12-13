"""Train and resume the preregistered model × seed matrix on event-driven rollouts."""
import argparse
from dataclasses import asdict
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import time

import numpy as np
import torch

from marl.env_wrapper import ABLATIONS, FULL, HET, MIX, NOREV, RULE, RAW_FRAME_FRACTION_SCALE, TRAIN_SEEDS, VARIANTS
from marl import write_json
from marl.mappo import PPOConfig, Pool, ROLLOUT_TEMPERATURE, setup_compute, update
from marl.networks import Model


def write_pt(path, value):
    temp = path.with_suffix(".tmp")
    torch.save(value, temp)
    os.replace(temp, path)


def slug(name):
    return name.replace("w/o ", "without-").replace(" ", "-")


def run_path(base, method, regime, seed):
    return Path(base)/"models"/f"{slug(method)}_{regime}_{seed}"


def matrix():
    return ([(m, "Combined", s) for m in (FULL,HET,*ABLATIONS)
             for s in (TRAIN_SEEDS if m == FULL else TRAIN_SEEDS[:3])]
            + [(FULL, r, s) for r in list(MIX)[:3] for s in TRAIN_SEEDS[:3]])


def aggregate(rows):
    return {k:float(np.mean(v)) if v else None for k in rows[0]
            for v in [[row[k] for row in rows if row[k] is not None]]}


def configs(method, regime, n, m, count, rng, cache, dev=False):
    split = "dev" if dev is True else dev or "train"
    if split not in ("train", "dev", "dev2"):
        raise ValueError(f"unsupported training/validation split {split}")
    out = []
    order = np.arange(count) if dev else rng.permutation(count)
    for i in order:
        if regime == "Combined":
            mix = list(MIX)[i%3]
        else:
            mix = regime
        team = ("SA-Het","MA-Het")[i//3%2]
        kwargs = dict(method=method, n=n, m=m, team=team, mix=mix, split=split,
                      cache_dir=str(cache))
        epis = (460100 if split == "dev2" else 450100)+int(i) if dev else int(rng.integers(100000, 400000))
        out.append((kwargs, epis))
    return out


def source_hashes():
    import coral, marl
    paths = list(Path(coral.__file__).parent.glob("*.py"))+list(Path(marl.__file__).parent.glob("*.py"))
    paths.extend(Path(__file__).with_name(name) for name in ("run_layer2_train.py","run_layer2_eval.py","statistical_analysis.py"))
    return {p.parent.name+"/"+p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}


def train_one(args, pool, method, regime, seed):
    path = run_path(args.runs, method, regime, seed)
    path.mkdir(parents=True, exist_ok=True)
    limit = args.max_updates + args.recovery_updates*args.max_recoveries
    if (path/"complete.json").exists():
        prior = json.loads((path/"complete.json").read_text())
        recorded = json.loads((path/"curve.json").read_text())["config"]
        if recorded["code_sha256"] != source_hashes() or recorded["max_updates"] != args.max_updates:
            raise ValueError(f"completed run used another protocol: {path}")
        if (prior["converged"] and not args.smoke) or prior["update"]>=limit:
            return
        (path/"complete.json").replace(path/f"phase_{prior['update']}_status.json")
    rng = np.random.default_rng(seed)
    torch.manual_seed(seed)
    model = Model(share_intention=VARIANTS[method].use_intention).to(args.device)
    ppo = PPOConfig()
    fp16 = torch.device(args.device).type == "cuda" and torch.cuda.get_device_capability(args.device)[0] < 8
    scaler = torch.amp.GradScaler("cuda", init_scale=256.) if fp16 else None
    cuda = args.device.startswith("cuda")
    opt = torch.optim.Adam(model.parameters(), lr=ppo.learning_rate, eps=1e-5, fused=cuda)
    train_networks = None
    cfg = dict(method=method, training_regime=regime, seed=seed, ppo=asdict(ppo),
               variant=asdict(VARIANTS[method]), min_updates=args.min_updates, max_updates=args.max_updates,
               recovery_updates=args.recovery_updates,max_recoveries=args.max_recoveries,
               recovery_rule="after a full unsuccessful primary phase, restore the best development checkpoint; reset Adam, halve its floor learning rate per recovery, and collect at least five new validation checks",
               episodes_per_update=args.episodes, eval_every=args.eval_every, validation_episodes=16,
               optimizer_precision=("fp16 with gradient scaling" if fp16 else "bf16" if args.device.startswith("cuda") else "fp32"),
               actor_width=32, rollout_inference="CPU, one thread per worker; synchronized frozen weights", size_probabilities={"6x12": .25, "9x18": .5, "12x24": .25},
               rollout_temperature=ROLLOUT_TEMPERATURE, compile_trainer=args.compile_trainer,
               local_advantage="A_i = standardize(A_team + 0.30*C_i - 0.25*I(reassign a still-legal unlocked leg) - 0.08*(sum(c_i)-1)*I(actual dispatch)); C_i assigns physical service outcomes, leg time and retrieval-chain credit to originating actions",
               selection="highest dev1 retrieval among trained checkpoints; break equal retrieval by lowest AWAR then fewest revisions",
               training_streams="separate deterministic scenario, action, and minibatch streams per seed and update",
               combined_sampling="stratified across the three named mixtures and both teams within each update",
               entropy_schedule=[.015, .002], learning_rate_schedule=[3e-4, 3e-5],
               patience=args.patience, standard_horizon=90., length=14., bay_budget=30.,
               shaping="physical retrieval +10, new certificate +1.2, closure +0.8, progressing closed clear +0.6, clear -0.5, disturbance -0.15/unit, wasted view -0.3, revision -0.2, time -0.015/s and unfinished -1",
               initial_stay_logits="trainable idle -2; moving +1.8 plus half log(alternatives)",
               raw_frame_fraction_unit=RAW_FRAME_FRACTION_SCALE if not VARIANTS[method].use_corridor_features else None,
               geometry_split="train 3100000..3100063; dev1 4100000..4100063; one-shot dev2 4200000..4200063; held-out per episode/slot from 5100000",
               device=args.device, workers=args.workers, niceness=os.getpriority(os.PRIO_PROCESS,0),
               gpu=torch.cuda.get_device_name(0) if args.device.startswith("cuda") else None,
               cuda=torch.version.cuda, torch=str(torch.__version__), numpy=np.__version__,
               python=sys.version, hostname=platform.node(), cpu_affinity=sorted(os.sched_getaffinity(0)),
               thread_settings={k:os.environ.get(k) for k in ("OMP_NUM_THREADS","OPENBLAS_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS","VECLIB_MAXIMUM_THREADS","CUDA_VISIBLE_DEVICES")},
               code_sha256=source_hashes())
    previous = path/"latest.pt"
    first, best, best_u, history = 0, -1., 0, []
    if previous.exists():
        data = torch.load(previous, map_location=args.device, weights_only=False)
        for key in ("method","training_regime","seed","ppo","variant","episodes_per_update","eval_every","patience","min_updates","max_updates","code_sha256","compile_trainer"):
            if data["config"][key] != cfg[key]:
                raise ValueError(f"resume configuration mismatch {key}")
        model.load_state_dict(data["model"])
        opt.load_state_dict(data["optimizer"])
        if scaler is not None and data.get("scaler") is not None:
            scaler.load_state_dict(data["scaler"])
        rng.bit_generator.state = data["rng"]
        first, best, best_u, history = data["update"]+1, data["best"], data["best_update"], data["history"]
    cache = Path(args.runs)/"scenes"
    for u in range(first, limit+1):
        begin = time.monotonic()
        if args.device.startswith("cuda"):
            torch.cuda.reset_peak_memory_stats()
        row = dict(update=u, train_episodes=u*args.episodes)
        phase = 0 if u<=args.max_updates else 1+(u-args.max_updates-1)//args.recovery_updates
        phase_start = 0 if not phase else args.max_updates+1+(phase-1)*args.recovery_updates
        if phase and u==phase_start:
            checkpoint=torch.load(path/"best.pt",map_location=args.device,weights_only=False)
            model.load_state_dict(checkpoint["model"])
            opt=torch.optim.Adam(model.parameters(),lr=ppo.learning_rate,eps=1e-5,fused=cuda)
            row["recovery"]=dict(phase=phase,restored_update=checkpoint["update"],
                                 restored_validation=best,previous_update=u-1)
        if u:
            scenario_rng, action_rng, update_rng = [np.random.default_rng(np.random.SeedSequence([seed,u,stream]))
                                                   for stream in range(3)]
            n = int(scenario_rng.choice([6,9,12], p=[.25,.5,.25]))
            m = 2*n
            batch = configs(method, regime, n, m, args.episodes, scenario_rng, cache)
            paths, scores = pool.rollouts(batch, model, args.device, action_rng)
            row["rollout_seconds"] = time.monotonic()-begin
            optimize_start = time.monotonic()
            progress = min((u-1)/max(1,args.max_updates-1), 1.)
            lr = ppo.learning_rate*(.10 + .90*(1+math.cos(math.pi*progress))/2)
            if phase:
                lr *= .5**phase
            for group in opt.param_groups:
                group["lr"] = lr
            row.update(train=aggregate(scores), train_instances=[dict(seed=s,team=c["team"],mix=c["mix"]) for c,s in batch],
                       n=n,m=m, learning_rate=lr,
                       losses=update(model,opt,paths,args.device,update_rng,ppo,.013*(1-progress)+.002,scaler,train_networks))
            row["optimizer_seconds"] = time.monotonic()-optimize_start
        if u%args.eval_every == 0 or u==limit:
            val = configs(method, regime, 9,18,16,rng,cache,dev=True)
            _, results = pool.rollouts(val,model,args.device)
            row["validation"] = aggregate(results)
            row["validation_episodes"] = [dict(seed=ep, team=c["team"], mix=c["mix"], **result)
                                          for (c, ep), result in zip(val, results)]
            row["validation_episode_retrieval"] = [x["retrieval_rate"] for x in results]
            score = row["validation"]["retrieval_rate"]
            previous_val = history[best_u]["validation"] if history and best_u else None
            equal_better = previous_val is not None and abs(score-best) < 1e-12 and (
                row["validation"]["awar"], row["validation"]["revisions_per_episode"]) < (
                previous_val["awar"], previous_val["revisions_per_episode"])
            if u and (best_u == 0 or score > best+1e-12 or equal_better):
                best, best_u = score, u
                write_pt(path/"best.pt", dict(model=model.state_dict(), update=u, config=cfg))
        row["seconds"] = time.monotonic()-begin
        if args.device.startswith("cuda"):
            row["gpu_peak_reserved_mib"] = torch.cuda.max_memory_reserved()/2**20
        history.append(row)
        write_json(path/"curve.json", dict(config=cfg, trajectory=history))
        write_pt(previous, dict(model=model.state_dict(), optimizer=opt.state_dict(), rng=rng.bit_generator.state,
                                update=u,best=best,best_update=best_u,history=history,config=cfg,
                                scaler=scaler.state_dict() if scaler is not None else None))
        if "validation" in row:
            curves(args.runs)
        print(method, regime, seed, u, row.get("validation",{}).get("retrieval_rate"),round(row["seconds"],1), flush=True)
        checks = [x["validation"]["retrieval_rate"] for x in history if "validation" in x]
        # An early stop records a development plateau. At the fixed maximum
        # record a budget stop even when the recent development curve is unstable.
        tail = [x["validation"]["retrieval_rate"] for x in history if x["update"]>=phase_start
                and "validation" in x][-args.patience:]
        converged = (u >= args.min_updates and "validation" in row and len(tail)==args.patience
                     and best_u > 0 and u-best_u >= (args.patience-1)*args.eval_every
                     and max(tail)-min(tail) <= .085 and np.mean(tail) >= best-.065)
        phase_end=args.max_updates+phase*args.recovery_updates
        if u==phase_end and u<limit and not converged:
            write_json(path/f"phase_{u}_status.json",dict(converged=False,update=u,best_update=best_u,
                       best_validation=best,initial_validation=checks[0]))
        if (converged and not args.smoke) or u==limit:
            write_json(path/"complete.json", dict(converged=bool(converged),update=u,
                       stopping_reason="dev_plateau" if converged else "max_updates",
                       recovery_phases=phase,
                       best_update=best_u,best_validation=best,initial_validation=checks[0]))
            return


def curves(base):
    rows = []
    for method, regime, seed in matrix():
        p = run_path(base, method, regime, seed)
        if (p/"curve.json").exists():
            data = json.loads((p/"curve.json").read_text())
            data["status"] = json.loads((p/"complete.json").read_text()) if (p/"complete.json").exists() else {"running":True}
            rows.append(data)
    write_json(Path(base)/"layer2_training_curves.json", dict(expected_runs=len(matrix()),runs=rows))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs",default="runs/layer2")
    parser.add_argument("--device",default="cuda")
    parser.add_argument("--workers",type=int,default=3,choices=range(1,4))
    parser.add_argument("--episodes",type=int,default=12)
    parser.add_argument("--min-updates",type=int,default=48)
    parser.add_argument("--max-updates",type=int,default=96)
    parser.add_argument("--recovery-updates",type=int,default=96)
    parser.add_argument("--max-recoveries",type=int,default=0)
    parser.add_argument("--eval-every",type=int,default=8)
    parser.add_argument("--patience",type=int,default=5)
    parser.add_argument("--only",help="run one method (all corresponding seeds/regimes)")
    parser.add_argument("--export",action="store_true")
    parser.add_argument("--compile-trainer",action="store_true",help="compile GPU training forwards, retaining eager rollout/checkpoint format")
    parser.add_argument("--smoke",action="store_true",help="both seed-101 development runs; no held-out evaluation")
    parser.add_argument("--pipeline",action="store_true",help="after the full matrix, execute all held-out suites and statistics")
    args=parser.parse_args()
    if args.recovery_updates<1 or args.max_recoveries<0:
        parser.error("recovery updates must be positive and the number of recovery phases nonnegative")
    if args.export:
        curves(args.runs)
        return
    if args.compile_trainer:
        parser.error("the independent dev2 protocol uses eager training")
    if args.smoke and (args.max_updates != 96 or args.min_updates != 48 or args.episodes != 12):
        parser.error("dev2 verifies frozen weights from a 96-update pair with 12 episodes per update")
    root = Path(args.runs)
    if args.smoke:
        if args.pipeline or args.only or args.max_updates > 100 or args.max_recoveries:
            parser.error("smoke requires both methods, at most 100 updates, and no pipeline or recovery")
        args.runs = root/"smoke"
    else:
        gate = root/"smoke_gate.json"
        decision = json.loads(gate.read_text()) if gate.is_file() else {}
        if decision.get("split") != "dev2" or not decision.get("passed") or decision.get("code_sha256") != source_hashes():
            parser.error("full training requires a passed development gate for this code version")
        if args.compile_trainer != decision.get("compile_trainer", False):
            parser.error("use the trainer mode measured by the development gate")
    os.makedirs(args.runs, exist_ok=True)
    guard = open(Path(args.runs)/"training.lock","a")
    fcntl.flock(guard, fcntl.LOCK_EX | fcntl.LOCK_NB)
    setup_compute(args.device, trainer=True)
    pool = Pool(args.workers)
    try:
        jobs = [(m, "Combined", 101) for m in (FULL, HET)] if args.smoke else matrix()
        for method, regime, seed in jobs:
            if args.only is None or args.only==method:
                train_one(args,pool,method,regime,seed)
                curves(args.runs)
    finally:
        pool.close()
    if args.smoke:
        from run_layer2_eval import verify_dev2
        verify_dev2(root, args.workers)
        return
    if args.pipeline:
        if args.only:
            raise ValueError("a full-matrix pipeline requires all methods")
        subprocess.run(["uptime"],check=True)
        subprocess.run(["ps","-u",os.getlogin() if os.isatty(0) else str(os.getuid()),"-o","pid,pcpu,ni,comm","--sort=-pcpu"],check=True)
        if args.device.startswith("cuda"):
            lines=subprocess.check_output(["nvidia-smi","--query-gpu=uuid,memory.free,utilization.gpu","--format=csv,noheader,nounits"],text=True)
            choices=[(int(usage),-int(free),uid.strip()) for uid,free,usage in
                     (line.split(",") for line in lines.splitlines()) if int(free)>=3000]
            if not choices:
                raise RuntimeError("insufficient free GPU memory for held-out evaluation")
            os.environ["CUDA_VISIBLE_DEVICES"]=min(choices)[2]
        print("Starting held-out evaluation with GPU",os.environ.get("CUDA_VISIBLE_DEVICES"),flush=True)
        script=Path(__file__).with_name("run_layer2_eval.py")
        os.execv(sys.executable,[sys.executable,"-B","-u",str(script),"--runs",str(args.runs),
                                 "--device",args.device,"--analyze"])


if __name__=="__main__":
    main()

