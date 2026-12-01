"""Unchanged numerical helpers of the frozen Stage 2 Exp B script."""

import numpy as np

EPS = 1e-12
SEED = 500952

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
