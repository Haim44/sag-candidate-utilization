"""Offline risk/coverage and calibration on the submitted Qwen SAG anchor."""
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from stage2_step0 import OUT, json_write, load_data
from scripts.run_sag2_joint_risk_ablation import valid_scored
from scripts.sag2_cta_ebc_v5_calibrator import normalize_answer

EPS = 1e-12
SEED = 500952


def proposal(candidates):
    return min(candidates,key=lambda c:(-c["utility"],-c["gain_probability"],
                                       c["harm_probability"],c["normalized"]),default=None)


def joint_proposal(c,e):
    if c and e and c["normalized"]!=e["normalized"] and abs(c["utility"]-e["utility"])<=EPS:
        return None
    return max([x for x in (c,e) if x],key=lambda c:c["utility"],default=None)


def stats(deltas, actions):
    n = len(deltas)
    won, lost = int((deltas>EPS).sum()), int((deltas < -EPS).sum())
    n_act = int(actions.sum())
    return dict(n=n,actions=n_act,coverage=n_act/n,wins=won,losses=lost,ties=n-won-lost,
                harms=lost,within_action_harm=lost/n_act if n_act else None,
                overall_harm=lost/n,net_delta_f1=float(deltas.mean()))


def cluster_weights(questions):
    groups = list(dict.fromkeys(questions))
    ids = {q:i for i,q in enumerate(groups)}
    rng = np.random.default_rng(SEED)
    counts = rng.multinomial(len(groups), np.repeat(1/len(groups),len(groups)),size=10000)
    return counts[:,[ids[q] for q in questions]],len(groups)


def curve(weights, delta, cutoff_order):
    n = len(delta)
    points = []
    m = len(cutoff_order)
    sizes = sorted({0,m,*range(1,min(10,m)+1),*(round(p*n) for p in np.arange(.05,1.01,.05) if round(p*n)<=m)})
    for k in sizes:
        act = np.zeros(n,dtype=bool)
        act[cutoff_order[:k]] = True
        v = np.where(act,delta,0)
        harm = v < -EPS
        samples = weights.sum(axis=1)
        action_count = weights @ act.astype(int)
        harm_count = weights @ harm.astype(int)
        fx = (weights @ v) / samples
        cond = action_count > 0
        points.append({**stats(v,act),
            "overall_harm_ci95": np.quantile(harm_count/samples,[.025,.975]).tolist(),
            "within_action_harm_ci95": np.quantile(harm_count[cond]/action_count[cond],[.025,.975]).tolist() if cond.any() else None,
            "net_delta_f1_ci95":np.quantile(fx,[.025,.975]).tolist()})
    return points


def majority_at(k, majority_conf, majority_delta):
    groups = [np.flatnonzero(majority_conf==votes) for votes in (3,2)]
    assert sum(len(g) for g in groups)>=k
    rng = np.random.default_rng(SEED)
    samples = []
    for _ in range(1000):
        order = np.concatenate([rng.permutation(g) for g in groups])
        a = np.zeros(len(majority_delta),dtype=bool)
        a[order[:k]] = True
        samples.append(stats(np.where(a,majority_delta,0),a))
    return {"iterations":len(samples),"seed":SEED,
            "interval_type":"random tie-break percentile interval at matched number of replacements",
            **{key:{"mean":float(np.mean([r[key] for r in samples])),
                    "interval95":np.quantile([r[key] for r in samples],[.025,.975]).tolist()}
               for key in samples[0] if samples[0][key] is not None}}


def calibration(rows, event):
    probability = np.array([r[event+"_probability"] for r in rows],dtype=float)
    truth = np.array([(r["delta"]>EPS if event=="gain" else r["delta"] < -EPS) for r in rows],dtype=float)
    bins = np.minimum((10*probability).astype(int),9)
    table = []
    ece = 0.0
    for j in range(10):
        selected = bins==j
        count = int(selected.sum())
        confidence = float(probability[selected].mean()) if count else None
        frequency = float(truth[selected].mean()) if count else None
        if count:
            ece += count*abs(confidence-frequency)/len(truth)
        table.append(dict(lower=j/10,upper=(j+1)/10,n=count,positives=int(truth[selected].sum()),
                          mean_probability=confidence,empirical_frequency=frequency))
    return dict(brier=float(np.mean((probability-truth)**2)) if len(rows) else None,
                ece=ece if len(rows) else None,n=len(rows),positive_events=int(truth.sum()),bins=table)


def figures(dataset,risk,cal):
    path = OUT/"exp_b_figures"
    path.mkdir(exist_ok=True)
    fig, axes = plt.subplots(1,2,figsize=(10,4),layout="constrained")
    for ax,name,title in zip(axes,("within_action_harm","net_delta_f1"),("Within-action harmful replacements (%)","Net change in F1 (pp)")):
        pts = [p for p in risk["curve_points"] if p[name] is not None]
        x = [100*p["coverage"] for p in pts]
        y = [100*p[name] for p in pts]
        low,high = zip(*[[100*v for v in p[name+"_ci95"]] for p in pts])
        ax.plot(x,y,color="#1c657c",label="Utility-ranked Joint")
        ax.fill_between(x,low,high,color="#1c657c",alpha=.18,linewidth=0,label="95% bootstrap interval")
        native = risk["native_points"]["joint"]
        if native[name] is not None:
            ax.scatter(100*native["coverage"],100*native[name],color="#c75135",label="Native Joint",zorder=3)
        ax.set(xlabel="Replacement coverage (%)",ylabel=title)
        ax.grid(alpha=.18)
    axes[0].legend(frameon=False,fontsize=8)
    fig.suptitle(dataset)
    for suffix in ("png","pdf"):
        fig.savefig(path/f"risk_coverage_{dataset}.{suffix}",dpi=300)
    plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(10,4),layout="constrained")
    for ax,name in zip(axes,("gain","harm")):
        ax.plot([0,1],[0,1],color="#757575",linestyle="--",linewidth=1)
        for label,values,color in (("All",cal["overall"],"#243942"),("CTA",cal["by_branch"]["CTA"],"#1c657c"),
                                   ("EBC",cal["by_branch"]["EBC"],"#c75135")):
            pts = [b for b in values[name]["bins"] if b["n"]]
            ax.plot([p["mean_probability"] for p in pts],[p["empirical_frequency"] for p in pts],
                    marker="o",markersize=3,label=f'{label} (n={values[name]["n"]})',color=color)
        ax.set(xlim=(0,1),ylim=(0,1),xlabel="Mean predicted probability",ylabel="Observed frequency",
               title="Gain" if name=="gain" else "Harm")
        ax.grid(alpha=.18)
        ax.legend(frameon=False,fontsize=8)
    fig.suptitle(dataset)
    for suffix in ("png","pdf"):
        fig.savefig(path/f"reliability_{dataset}.{suffix}",dpi=300)
    plt.close(fig)


def main():
    data = load_data()
    risk,cal = {},{}
    evidence_rows = []
    for dataset,d in data.items():
        scored, details = [], []
        test = d["splits"]["test"]
        for qid in test:
            packet = d["e2e"][qid]["answer_layer_a0"]
            current = packet["record"]["original_answer"]
            f0 = d["score"](current,qid)["f1"]
            branches = {}
            for label,arm in (("CTA","cta"),("EBC","ebc")):
                branches[arm] = valid_scored(current,packet[arm+"_candidates"],d["models"][arm])
                for r in branches[arm]:
                    scored.append(dict(question_id=qid,branch=label,answer=r["answer"],
                                       gain_probability=r["gain_probability"],harm_probability=r["harm_probability"],
                                       delta=d["score"](r["answer"],qid)["f1"]-f0))
            proposed = joint_proposal(proposal(branches["cta"]),proposal(branches["ebc"]))
            native_delta = d["score"](packet["answer"],qid)["f1"] - f0
            majority = d["vote"][qid]
            votes = majority["majority_vote"]
            winner = votes.get("winner_trajectory")
            confidence = max(map(len,votes["groups"].values()),default=0)
            mv = majority["trajectory_answers"][int(winner)-1] if winner is not None and confidence>=2 else current
            details.append(dict(question_id=qid,native_delta=native_delta,
                native_action=normalize_answer(packet["answer"])!=normalize_answer(current),
                relaxed_joint_delta=d["score"](proposed["answer"],qid)["f1"]-f0 if proposed else 0,
                utility=proposed["utility"] if proposed else None,
                majority_delta=d["score"](mv,qid)["f1"]-f0,majority_confidence=confidence if normalize_answer(mv)!=normalize_answer(current) else 0))
        delta = np.array([r["relaxed_joint_delta"] for r in details])
        nd = np.array([r["native_delta"] for r in details])
        na = np.array([r["native_action"] for r in details],dtype=bool)
        conf = np.array([r["majority_confidence"] for r in details])
        md = np.array([r["majority_delta"] for r in details])
        assert int(na.sum())=={"2wikimultihopqa":5,"musique":19,"hotpotqa":6}[dataset]
        assert int((conf>0).sum())=={"2wikimultihopqa":44,"musique":60,"hotpotqa":7}[dataset]
        eligible = sorted([i for i,r in enumerate(details) if r["utility"] is not None],
                          key=lambda i:(-details[i]["utility"],details[i]["question_id"]))
        weights,n_groups = cluster_weights([d["samples"][q]["question"].strip() for q in test])
        risk[dataset] = dict(bootstrap_clusters=n_groups,bootstrap_draws=len(weights),seed=SEED,
            native_points=dict(joint=stats(nd,na),majority_at_native_joint_coverage=majority_at(int(na.sum()),conf,md)),
            curve_points=curve(weights,delta,eligible))
        cal[dataset] = dict(overall={event:calibration(scored,event) for event in ("gain","harm")},
            by_branch={branch:{event:calibration([r for r in scored if r["branch"]==branch],event)
                               for event in ("gain","harm")} for branch in ("CTA","EBC")})
        evidence_rows.append(dict(dataset=dataset,proposals=details,calibration_candidates=scored))
        figures(dataset,risk[dataset],cal[dataset])
        print("Completed Exp B dataset",dataset,n_groups,cal[dataset]["overall"]["gain"]["n"],flush=True)
    assert risk["musique"]["bootstrap_clusters"]==199
    json_write(OUT/"local_replay/exp_b_per_question.json",evidence_rows)
    json_write(OUT/"exp_b_risk_coverage.json",dict(provider_calls=0,per_dataset=risk,
        ranking="Relaxed Joint using gain minus harm across fixed eligible CTA and EBC proposals; native point uses original gates.",
        bootstrap_definition="Pairs sampled by question cluster at fixed original quota and ranking; no test labels enter ranking.",
        units="Rates and token F1 in [0,1]; figures scale by 100."))
    json_write(OUT/"exp_b_calibration.json",dict(provider_calls=0,per_dataset=cal,
        method="Ten fixed equal-width probability bins, all eligible candidates scored before gate. CTA/EBC candidates counted by source branch."))


if __name__=="__main__":
    main()
