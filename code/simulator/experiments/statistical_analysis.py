"""Pair by held-out episode, preserve shared training seeds, and control family error."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np

from marl.env_wrapper import FULL, RULE, CONS, ORACLE
from marl import write_json


def signed_rank(d):
    """Exact two-sided sign-flip distribution, average ranks for ties, drop zeros."""
    d=np.round(np.asarray(d,float),12)
    d=d[d!=0]
    if not len(d):
        return 1.,0.,0
    abs_d=np.abs(d)
    rank2=np.array([2*sum(abs_d<x)+sum(abs_d==x)+1 for x in abs_d],int)
    w=int(rank2[d>0].sum())
    mass=[1]
    for rank in rank2:
        nxt=mass+[0]*int(rank)
        for j,count in enumerate(mass):
            nxt[j+rank]+=count
        mass=nxt
    small=min(w,sum(rank2)-w)
    p=min(1.,2*sum(mass[:small+1])/(2**len(d)))
    return float(p),small/2.,len(d)


def holm(rows):
    ordered=sorted(rows,key=lambda x:x["p_raw"])
    previous=0.
    for i,r in enumerate(ordered):
        previous=max(previous,min(1.,(len(rows)-i)*r["p_raw"]))
        r["p_holm"]=previous
        r["reject_0.05"]=bool(previous<.05)


def compare(a,b,metric,seed,reps=10000):
    def table(rows):
        result=defaultdict(dict)
        for row in rows:
            key=row["training_seed"] or 0
            result[row["episode_seed"]][key]=row[metric]
        return result
    x,y=table(a),table(b)
    if set(x)!=set(y):
        raise ValueError("unpaired held-out episodes")
    xkeys=sorted(next(iter(x.values()))); ykeys=sorted(next(iter(y.values())))
    eps=sorted(x)
    xa=np.array([[x[e][k] for k in xkeys] for e in eps],float)
    ya=np.array([[y[e][k] for k in ykeys] for e in eps],float)
    # For regime-conditional quantities, a scene with no eligible bay is missing.
    ok=np.isfinite(xa).all(axis=1)&np.isfinite(ya).all(axis=1)
    xa,ya=xa[ok],ya[ok]
    if not len(xa):
        return None
    m,n=xa.mean(axis=1),ya.mean(axis=1)
    d=m-n
    p,w,k=signed_rank(d)
    rng=np.random.default_rng(seed)
    ci, crossed=[],[]
    for _ in range(0,reps,200):
        size=min(200,reps-len(ci))
        e=rng.integers(len(d),size=(size,len(d)))
        ii=rng.integers(len(xkeys),size=(size,len(xkeys)))
        # Resample paired training seeds jointly and the extra seeds separately.
        # Stratification preserves each method's original seed weights (5 vs 3).
        shared = sorted(set(xkeys) & set(ykeys))
        if shared:
            shared_draw = rng.integers(len(shared), size=(size,len(shared)))
            xonly = [k for k in xkeys if k not in shared]
            yonly = [k for k in ykeys if k not in shared]
            def draw(keys, extra):
                paired = np.array([keys.index(k) for k in shared])[shared_draw]
                if not extra:
                    return paired
                extra_ids = np.array([keys.index(k) for k in extra])
                return np.column_stack((paired, rng.choice(extra_ids,(size,len(extra)))))
            ii, jj = draw(xkeys, xonly), draw(ykeys, yonly)
        else:
            jj = rng.integers(len(ykeys),size=(size,len(ykeys)))
        ci.extend(d[e].mean(1))
        crossed.extend((xa[e[:,:,None],ii[:,None,:]].mean((1,2))-ya[e[:,:,None],jj[:,None,:]].mean((1,2))))
    sd=d.std(ddof=1) if len(d)>1 else 0.
    return dict(p_raw=p,statistic=w,nonzero_pairs=k,n_episodes=len(d),excluded_episodes=int(sum(~ok)),
                training_seeds_ours=xkeys,training_seeds_comparator=ykeys,ours=float(m.mean()),comparator=float(n.mean()),
                difference=float(d.mean()),paired_episode_ci95=np.quantile(ci,[.025,.975]).tolist(),
                crossed_seed_episode_ci95=np.quantile(crossed,[.025,.975]).tolist(),
                cliffs_delta=float(np.sign(m[:,None]-n).mean()),paired_cohen_dz=float(d.mean()/sd) if sd>1e-14 else None,
                direction="ours minus comparator")


def test_family(rows,metrics,family):
    grouped=defaultdict(lambda:defaultdict(list))
    for r in rows:
        grouped[r["scenario"]][r["method"]].append(r)
    results=[]
    for scenario,methods in sorted(grouped.items()):
        for method,data in sorted(methods.items()):
            if method==FULL:
                continue
            for metric in metrics:
                label=f"{family}/{scenario}/{method}/{metric}"
                seed=int.from_bytes(hashlib.sha256(label.encode()).digest()[:8],"little")
                result=compare(methods[FULL],data,metric,seed)
                if result:
                    results.append(dict(family=family,scenario=scenario,comparator_method=method,metric=metric,**result))
    holm(results)
    return results


def report(runs):
    main,abl,stress,curves=[json.loads((runs/f).read_text()) for f in
           ("layer2_main_results.json","layer2_ablation_results.json","layer2_scalability_generalization.json","layer2_training_curves.json")]
    primary=test_family(main["rollouts"],["retrieval_rate"],"primary_main")
    ablation=test_family(abl["rollouts"],["retrieval_rate"],"primary_ablation")
    other=test_family(main["rollouts"],["makespan","wasted_views_per_bay","awar","clearings_per_bay","disturbance"],"secondary_main")
    ood=test_family(stress["ood"]["rollouts"],["retrieval_rate","false_closure_rate_V"],"exploratory_ood")
    scale=test_family(stress["scalability"]["rollouts"],["retrieval_rate","throughput","compute_ms_per_decision"],"secondary_scalability")
    gen=defaultdict(lambda:defaultdict(list))
    for r in stress["generalization"]["rollouts"]:
        gen[r["scenario"]][r["training_regime"]].append(r)
    generalization=[]
    for scenario,cells in sorted(gen.items()):
        for training_regime,records in sorted(cells.items()):
            if training_regime!="Combined":
                result=compare(cells["Combined"],records,"retrieval_rate",19317)
                result["direction"]="combined minus single-regime training"
                generalization.append(dict(scenario=scenario,comparator_training_regime=training_regime,**result))
    holm(generalization)
    shifts=[]
    standard=[r for r in main["rollouts"] if r["scenario"]=="SA-Het_Balanced_9x18_batch_n1.0_s0.0_c2-4"
              and r["method"]==FULL]
    for scenario in sorted({r["scenario"] for r in stress["ood"]["rollouts"]}):
        shifted=[r for r in stress["ood"]["rollouts"] if r["scenario"]==scenario and r["method"]==FULL]
        for metric in ("retrieval_rate","false_closure_rate_V","closure_rate_B"):
            result=compare(shifted,standard,metric,11479)
            if result:
                result["direction"]="stress minus matched standard"
                shifts.append(dict(scenario=scenario,metric=metric,**result))
    holm(shifts)
    training=[]
    for run in curves["runs"]:
        checks=[p["validation"]["retrieval_rate"] for p in run["trajectory"] if "validation" in p]
        training.append(dict(method=run["config"]["method"],regime=run["config"]["training_regime"],
                             seed=run["config"]["seed"],monotonic=bool(np.all(np.diff(checks)>=0)),**run["status"]))
    conditioning=[]
    for p in sorted((runs/"pilot"/"unscaled_raw_visibility").glob("*/complete.json")):
        conditioning.append(dict(run=p.parent.name,**json.loads(p.read_text())))
    output=dict(design="Episode is the paired sampling unit. Average training seeds first. Exact two-sided Wilcoxon sign rank with tied midranks and zero differences removed; Holm within each named family.",
                intervals="10000 percentile bootstrap samples per contrast: paired resampling of held-out episodes, plus crossed resampling of episodes and training seeds (shared training seeds paired, unmatched training seeds resampled in a separate stratum).",
                effect_sizes="Cliff delta compares marginal distributions of seed-averaged episodes. Cohen dz divides the mean paired difference by the sample standard deviation of the differences; undefined for zero variance.",
                bootstrap_resamples=10000,primary_main=primary,primary_ablation=ablation,secondary_main=other,
                exploratory_ood=ood,paired_ood_shifts=shifts,secondary_scalability=scale,
                secondary_generalization=generalization,training=training,development_unscaled_visibility=conditioning)
    write_json(runs/"statistical_report.json",output)
    def fmt(r):
        lo,hi=r["crossed_seed_episode_ci95"]
        return f'{100*r["difference"]:+.1f} 个百分点（95% 区间 {100*lo:+.1f} 至 {100*hi:+.1f}，Holm p={r["p_holm"]:.3g}）'
    lines=["# CORAL-2.0 多机器人货格取出实验", "",
           f'训练完成 {len(training)} 个模型，其中 {sum(r["converged"] for r in training)} 个满足预设开发集收敛判据。每个正式配置使用 50 个配对场景。各批次的取出率按时限内实际取出的目标统计，动态流的分母为实际到达任务数。',"",
           "## 限时取出率","",
           "| 场景 | CORAL-MARL | 规则调度 | 配对差异 |","|---|---:|---:|---|"]
    gate=main["metadata"]["smoke_gate"]
    lines[2:2]=[f'独立验证使用 dev2 的 16 个回合。CORAL-MARL 取出 {gate["scores"][FULL]["overall_hits"]}/288，规则法取出 {gate["scores"][RULE]["overall_hits"]}/288。检查点根据 dev1 选择，dev2 只用于这一次放行判断。',"",
        "训练时将团队 GAE 与机器人自身信用相加，再在批内标准化。自身项为 0.30 倍的服务与成功链信用，扣除每次放弃仍可执行路线的 0.25，以及每次实际派遣所携额外能力位的 0.08/位。执行时各机器人只使用公开的传感与团队状态。",""]
    for r in primary:
        if r["comparator_method"]==RULE:
            lines.append(f'| {r["scenario"]} | {r["ours"]:.1%} | {r["comparator"]:.1%} | {fmt(r)} |')
    nearest=min((r for r in primary if r["comparator_method"] in (RULE,CONS)),key=lambda r:r["difference"])
    recoveries=[r for r in training if r.get("recovery_phases",0)>0]
    lines+=["",f'相对两个几何或保守启发式的最小取出率差值出现在 {nearest["scenario"]}，对手为 {nearest["comparator_method"]}，差值为 {fmt(nearest)}。',"",
            "## 组件、扩展与鲁棒性",""]
    if recoveries:
        lines.append(f'- {len(recoveries)} 个模型在主阶段预算用尽后继续训练。每一轮恢复均从其开发集最佳检查点重新启动 Adam，降低学习率，并重新积累五次开发集评估后按原判据判断收敛。')
    full_runs=[run for run in curves["runs"] if run["config"]["method"]==FULL and run["config"]["training_regime"]=="Combined"]
    for metric,label in (("retrieval_rate","取出率"),("views_regime_V","V 类追加观察次数"),("views_regime_B","B 类追加观察次数"),
                         ("early_escalation_rate_B","B 类两次追加观察内清理比例"),("false_escalation_rate_V","V 类清理比例"),
                         ("revisions_per_episode","每回合改派次数")):
        traces=[[p["validation"][metric] for p in run["trajectory"] if "validation" in p] for run in full_runs]
        lines.append(f'- 五个全模型种子的开发集{label}从初始均值 {np.mean([t[0] for t in traces]):.3f} 变为末次评估均值 {np.mean([t[-1] for t in traces]):.3f}。')
    for method in sorted({r["comparator_method"] for r in ablation}):
        rows=[r for r in ablation if r["comparator_method"]==method]
        diff=[100*r["difference"] for r in rows]
        lines.append(f'- {method} 的三个场景中，完整方法与该消融的差值为 {min(diff):+.1f} 至 {max(diff):+.1f} 个百分点，其中 {sum(r["reject_0.05"] for r in rows)} 项达到校正后的显著性阈值。')
    for c in stress["scalability"]["summary"]:
        if c["method"]==FULL:
            ms=c["metrics"]
            lines.append(f'- {c["scenario"]} 的零样本取出率为 {ms["retrieval_rate"]["mean"]:.1%}，吞吐量为 {ms["throughput"]["mean"]:.2f} 件/分钟，单次联合决策平均 {ms["compute_ms_per_decision"]["mean"]:.2f} ms。')
    for c in stress["ood"]["summary"]:
        if c["method"]==FULL:
            lines.append(f'- {c["scenario"]} 的取出率为 {c["metrics"]["retrieval_rate"]["mean"]:.1%}，V 类货格误判闭合率为 {c["metrics"]["false_closure_rate_V"]["mean"]:.1%}。')
    for r in shifts:
        if "_n2.0_" in r["scenario"] and r["metric"]=="false_closure_rate_V":
            lines.append(f'- 深度噪声加倍后，相同种子与场景中 V 类误判闭合率相对标准噪声变化 {fmt(r)}。')
    lines+=["","### 跨遮挡分布泛化","",
            "分数为模型平均取出率除以相同测试分布上专训模型的平均取出率。","",
            "| 训练分布 | View-Heavy | Balanced | Block-Heavy |","|---|---:|---:|---:|"]
    for regime in ("View-Heavy","Balanced","Block-Heavy","Combined"):
        cells=[c for c in stress["generalization"]["summary"] if c["training_regime"]==regime]
        vals={stress["metadata"]["scenarios"][c["scenario"]]["mix"]:c["relative_to_specialist"] for c in cells}
        lines.append("| "+regime+" | "+" | ".join(f"{vals[k]:.3f}" if vals[k] is not None else "未定义" for k in ("View-Heavy","Balanced","Block-Heavy"))+" |")
    lines+=["","## 参照解与统计口径",""]
    states=defaultdict(int)
    for r in main["rollouts"]:
        for x in r.get("oracle_solutions",[]):
            states[x["status"]]+=1
    lines.append("主比较中 CBC 理想服务链排程的求解状态为 "+", ".join(f"{k} {v}" for k,v in sorted(states.items()))+"。调度器在真实仿真中执行该排程，各方法使用同一套传感器、执行器和时限。")
    for pilot in conditioning:
        if not pilot["converged"]:
            lines.append(f'- 开发记录中，{pilot["run"]} 在输入原始画幅比例时运行 {pilot["update"]} 次更新，最佳取出率 {pilot["best_validation"]:.1%}，初始取出率 {pilot["initial_validation"]:.1%}，未通过收敛判据。正式原始可见度模型统一采用标称杯体画幅占比 0.04 缩放该观测。')
    for c in stress["scalability"]["summary"]:
        if c["method"]==ORACLE:
            stats=c["metrics"]
            lines.append(f'- {c["scenario"]} 的 CBC 规划平均总耗时 {stats["mip_wall_seconds"]["mean"]:.2f} 秒，{stats["mip_episode_wall_budget_reached"]["mean"]:.0%} 的场景达到墙钟求解预算且未证明最优，物理回放平均取出率 {stats["retrieval_rate"]["mean"]:.1%}。')
    lines+=["","AWAR 的分母为派遣时携带的能力位总数。分子累计多余能力位，以及因途中撤销、过期到达、失败抓取、无效观察或在 D/V 货格上清理而浪费的已选能力位。每次派遣的每个能力位最多计一次。","",
            "置信区间同时重采样训练种子和测试场景。显著性检验先对同一场景的训练种子取均值，再应用双侧配对 Wilcoxon 检验和组内 Holm 校正。完整效应量、区间与失败诊断见 statistical_report.json。",""]
    dest=runs/"layer2_experiment_summary.md"
    tmp=dest.with_suffix(".tmp")
    tmp.write_text("\n".join(lines))
    tmp.replace(dest)


if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument("--runs",type=Path,default=Path("runs/layer2"))
    report(p.parse_args().runs)

