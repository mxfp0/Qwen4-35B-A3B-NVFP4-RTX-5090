"""Multi-run A/B analysis for a server that is not reproducible at T=0.

Separates the systematic effect of the candidate from run-to-run noise by averaging many runs per arm and
bootstrapping over positions / tasks. Usage: multirun.py <out.json> <results_dir>[,<results_dir>...] <ref_prefix> <cand_prefix>
"""
import collections, itertools, json, math, random, sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path.home() / ".agents/skills/llm-precision-audit/scripts"))
import analyze_audit as aa

out_path, dirs, REF, CAND = sys.argv[1], [Path(d) for d in sys.argv[2].split(",")], sys.argv[3], sys.argv[4]
rng = np.random.default_rng(0)
B = 2000


def runs(prefix, fname):
    found = []
    for d in dirs:
        for p in sorted(d.glob(f"{prefix}*/{fname}")):
            found.append(p)
    return found


def boot(values, weights=None):
    v = np.asarray(values, dtype=float)
    idx = rng.integers(0, len(v), size=(B, len(v)))
    m = v[idx].mean(axis=1)
    return {"mean": round(float(v.mean()), 5), "ci95": [round(float(np.percentile(m, 2.5)), 5), round(float(np.percentile(m, 97.5)), 5)], "n": len(v)}


# ---------------------------------------------------------------- teacher-forced logits
def load_logits(prefix):
    per_pos = collections.defaultdict(list)
    files = runs(prefix, "logits.json")
    for f in files:
        d = json.loads(f.read_text())
        for p in d["passages"]:
            for s in p["steps"]:
                per_pos[(p["id"], s["pos"])].append((p["domain"], s))
    return per_pos, len(files)


def pair_agree_within(tokens):
    n = len(tokens)
    c = collections.Counter(tokens)
    return sum(k * (k - 1) for k in c.values()) / (n * (n - 1))


def pair_agree_between(a, b):
    ca, cb = collections.Counter(a), collections.Counter(b)
    return sum(ca[t] * cb.get(t, 0) for t in ca) / (len(a) * len(b))


def mean_dist(steps):
    acc = collections.defaultdict(float)
    for s in steps:
        for t, lp in s["top_lp"].items():
            acc[t] += math.exp(lp)
    return {t: v / len(steps) for t, v in acc.items()}


def kl(p, q, eps=1e-6):
    keys = set(p) | set(q)
    rp, rq = max(eps, 1 - sum(p.values())), max(eps, 1 - sum(q.values()))
    out = rp * math.log(rp / rq)
    for t in keys:
        a, b = p.get(t, 0.0), q.get(t, 0.0)
        if a > 0:
            out += a * math.log(a / max(b, eps))
    return max(0.0, out)


def logits_section():
    ref, nr = load_logits(REF)
    cand, nc = load_logits(CAND)
    keys = sorted(set(ref) & set(cand))
    rows = collections.defaultdict(lambda: collections.defaultdict(list))
    for k in keys:
        dom = ref[k][0][0]
        r = [s for _, s in ref[k]]
        c = [s for _, s in cand[k]]
        tgt_r = [s["target_lp"] for s in r]
        tgt_c = [s["target_lp"] for s in c]
        rec = {}
        if all(v is not None for v in tgt_r + tgt_c):
            rec["d_target_lp"] = float(np.mean(tgt_c) - np.mean(tgt_r))
            rec["noise_sd_target_lp"] = float(np.std(tgt_r, ddof=1))
        target = r[0]["target_str"]
        rec["d_top1_acc"] = float(np.mean([s["pred_tok"] == target for s in c]) - np.mean([s["pred_tok"] == target for s in r]))
        rec["acc_ref"] = float(np.mean([s["pred_tok"] == target for s in r]))
        rec["acc_cand"] = float(np.mean([s["pred_tok"] == target for s in c]))
        pr, pc = [s["pred_tok"] for s in r], [s["pred_tok"] for s in c]
        rec["agree_rr"], rec["agree_cc"], rec["agree_cr"] = pair_agree_within(pr), pair_agree_within(pc), pair_agree_between(pc, pr)
        rec["excess_top1_disagreement"] = rec["agree_rr"] / 2 + rec["agree_cc"] / 2 - rec["agree_cr"]
        rec["modal_differs"] = float(collections.Counter(pr).most_common(1)[0][0] != collections.Counter(pc).most_common(1)[0][0])
        # total variation between the arms' top-1 token distributions, against a within-arm split of equal size
        def tv(x, y):
            cx, cy = collections.Counter(x), collections.Counter(y)
            return 0.5 * sum(abs(cx.get(t, 0) / len(x) - cy.get(t, 0) / len(y)) for t in set(cx) | set(cy))
        h = min(len(pr), len(pc)) // 2
        tw, tx = [], []
        for seed in range(8):
            ri = random.Random(seed * 3 + 1).sample(range(len(pr)), len(pr))
            ci = random.Random(seed * 3 + 2).sample(range(len(pc)), len(pc))
            ra, rb = [pr[i] for i in ri[:h]], [pr[i] for i in ri[h:2 * h]]
            ca, cb = [pc[i] for i in ci[:h]], [pc[i] for i in ci[h:2 * h]]
            tw.append((tv(ra, rb) + tv(ca, cb)) / 2)
            tx.append((tv(ra, ca) + tv(rb, cb)) / 2)
        rec["tv_top1_within_arm"], rec["tv_top1_cross_arm"] = float(np.mean(tw)), float(np.mean(tx))
        rec["tv_top1_excess"] = rec["tv_top1_cross_arm"] - rec["tv_top1_within_arm"]
        # systematic logprob shift on tokens seen in every run of both arms, noise-corrected
        core = set.intersection(*(set(s["top_lp"]) for s in r + c))
        modal = collections.Counter(pr).most_common(1)[0][0]
        if modal in core:
            a = np.array([s["top_lp"][modal] for s in r]); b = np.array([s["top_lp"][modal] for s in c])
            rec["sys_var_top1"] = float((b.mean() - a.mean()) ** 2 - a.var(ddof=1) / len(a) - b.var(ddof=1) / len(b))
            rec["noise_var_top1"] = float((a.var(ddof=1) + b.var(ddof=1)) / 2)
            rec["d_lp_top1"] = float(b.mean() - a.mean())
        ranked = sorted(core, key=lambda t: -np.mean([s["top_lp"][t] for s in r]))[:5]
        sv, nv = [], []
        for t in ranked:
            a = np.array([s["top_lp"][t] for s in r]); b = np.array([s["top_lp"][t] for s in c])
            sv.append((b.mean() - a.mean()) ** 2 - a.var(ddof=1) / len(a) - b.var(ddof=1) / len(b))
            nv.append((a.var(ddof=1) + b.var(ddof=1)) / 2)
        if sv:
            rec["sys_var_top5"], rec["noise_var_top5"] = float(np.mean(sv)), float(np.mean(nv))
        # split-half KL: cross-arm against within-ref at equal sample size
        hr, hc = len(r) // 2, len(c) // 2
        kc, kr = [], []
        for _ in range(4):
            ri = random.Random(len(kc) * 7 + 1).sample(range(len(r)), len(r))
            ci = random.Random(len(kc) * 7 + 2).sample(range(len(c)), len(c))
            ra, rb = mean_dist([r[i] for i in ri[:hr]]), mean_dist([r[i] for i in ri[hr:2 * hr]])
            ca = mean_dist([c[i] for i in ci[:min(hc, hr)]])
            kr.append(kl(ra, rb)); kc.append(kl(ra, ca))
        rec["kl_meandist_ref_ref"], rec["kl_meandist_ref_cand"] = float(np.mean(kr)), float(np.mean(kc))
        rec["kl_meandist_excess"] = rec["kl_meandist_ref_cand"] - rec["kl_meandist_ref_ref"]
        for name, v in rec.items():
            rows["all"][name].append(v); rows[dom][name].append(v)
    res = {"runs_ref": nr, "runs_cand": nc, "positions": len(keys)}
    for scope, cols in rows.items():
        sec = {k: boot(v) for k, v in cols.items()}
        dn = sec.get("d_target_lp")
        if dn:
            sec["ppl_delta_pct"] = {"mean": round(100 * (math.exp(-dn["mean"]) - 1), 4),
                                    "ci95": sorted(round(100 * (math.exp(-x) - 1), 4) for x in dn["ci95"])}
        for k in ("sys_var_top1", "sys_var_top5"):
            if k in sec:
                sec[k.replace("var", "rms")] = {"mean": round(math.sqrt(max(0, sec[k]["mean"])), 5),
                                                "ci95": [round(math.sqrt(max(0, x)), 5) for x in sec[k]["ci95"]]}
        for k in ("noise_var_top1", "noise_var_top5"):
            if k in sec:
                sec[k.replace("var", "sd_single_run")] = round(math.sqrt(sec[k]["mean"]), 5)
        res[scope] = sec
    return res


# ---------------------------------------------------------------- free-running greedy
def greedy_section():
    def load(prefix):
        per = collections.defaultdict(list)
        for f in runs(prefix, "greedy.json"):
            d = json.loads(f.read_text())
            for group in ("nothink", "think"):
                for item in d.get(group, []):
                    per[(group, item["id"])].append(item.get("tokens") or [])
        return per

    def first_div(a, b):
        n = min(len(a), len(b))
        return next((i for i in range(n) if a[i] != b[i]), n)

    ref, cand = load(REF), load(CAND)
    out = {}
    for group in ("nothink", "think"):
        rr, cr, cc, exact_rr, exact_cr = [], [], [], [], []
        for k in sorted(set(ref) & set(cand)):
            if k[0] != group:
                continue
            a, b = ref[k], cand[k]
            d_rr = [first_div(x, y) for x, y in itertools.combinations(a, 2)]
            d_cc = [first_div(x, y) for x, y in itertools.combinations(b, 2)]
            d_cr = [first_div(x, y) for x in a for y in b]
            rr.append(np.mean(d_rr)); cc.append(np.mean(d_cc)); cr.append(np.mean(d_cr))
            exact_rr.append(np.mean([x == y for x, y in itertools.combinations(a, 2)]))
            exact_cr.append(np.mean([x == y for x in a for y in b]))
        if rr:
            out[group] = {"prompts": len(rr), "mean_first_divergence_ref_ref": boot(rr), "mean_first_divergence_cand_cand": boot(cc),
                          "mean_first_divergence_cand_ref": boot(cr),
                          "paired_diff_cr_minus_rr": boot(np.array(cr) - (np.array(rr) + np.array(cc)) / 2),
                          "exact_match_rate_ref_ref": round(float(np.mean(exact_rr)), 4),
                          "exact_match_rate_cand_ref": round(float(np.mean(exact_cr)), 4)}
    return out


# ---------------------------------------------------------------- hard suites
def hard_section():
    out = {}
    tot_ref, tot_cand = collections.defaultdict(int), collections.defaultdict(int)
    for suite in ("bfcl", "cruxeval", "math500", "aime24"):
        def load(prefix):
            per = collections.defaultdict(list)
            names = []
            for f in runs(prefix, f"{suite}.json"):
                names.append(f.parent.name)
                for c in json.loads(f.read_text())["cases"]:
                    ok = aa._regrade_case(suite, c)
                    per[c["id"]].append("P" if ok else ("T" if c.get("finish_reason") == "length" else "W"))
            return per, names
        ref, rn = load(REF)
        cand, cn = load(CAND)
        ids = sorted(set(ref) & set(cand), key=str)
        pr = np.array([np.mean([x == "P" for x in ref[i]]) for i in ids])
        pc = np.array([np.mean([x == "P" for x in cand[i]]) for i in ids])
        wr = np.array([np.mean([x == "W" for x in ref[i]]) for i in ids])
        wc = np.array([np.mean([x == "W" for x in cand[i]]) for i in ids])
        per_run_ref = [sum(ref[i][k] == "P" for i in ids) for k in range(len(rn))]
        per_run_cand = [sum(cand[i][k] == "P" for i in ids) for k in range(len(cn))]
        for k, v in enumerate(per_run_ref): tot_ref[k] += v
        for k, v in enumerate(per_run_cand): tot_cand[k] += v
        big = sorted(((float(pc[j] - pr[j]), str(i), "".join(ref[i]), "".join(cand[i])) for j, i in enumerate(ids)), key=lambda x: x[0])
        out[suite] = {
            "tasks": len(ids), "runs_ref": len(rn), "runs_cand": len(cn),
            "per_run_pass_ref": per_run_ref, "per_run_pass_cand": per_run_cand,
            "pass_rate_ref_pct": round(100 * float(pr.mean()), 2), "pass_rate_cand_pct": round(100 * float(pc.mean()), 2),
            "delta_pass_rate_pts": {k: (round(100 * v, 3) if not isinstance(v, list) else [round(100 * x, 3) for x in v]) for k, v in boot(pc - pr).items() if k != "n"},
            "wrong_rate_ref_pct": round(100 * float(wr.mean()), 2), "wrong_rate_cand_pct": round(100 * float(wc.mean()), 2),
            "delta_wrong_rate_pts": {k: (round(100 * v, 3) if not isinstance(v, list) else [round(100 * x, 3) for x in v]) for k, v in boot(wc - wr).items() if k != "n"},
            "largest_drops": [b for b in big[:6] if b[0] <= -0.35], "largest_gains": [b for b in big[::-1][:6] if b[0] >= 0.35],
        }
    tr, tc = [tot_ref[k] for k in sorted(tot_ref)], [tot_cand[k] for k in sorted(tot_cand)]
    out["total_260"] = {"per_run_ref": tr, "per_run_cand": tc,
                        "mean_ref": round(float(np.mean(tr)), 2), "sd_ref": round(float(np.std(tr, ddof=1)), 2),
                        "mean_cand": round(float(np.mean(tc)), 2), "sd_cand": round(float(np.std(tc, ddof=1)), 2),
                        "diff_mean": round(float(np.mean(tc) - np.mean(tr)), 2),
                        "diff_se_run_level": round(float(math.sqrt(np.var(tr, ddof=1) / len(tr) + np.var(tc, ddof=1) / len(tc))), 2)}
    return out


report = {"logits": logits_section(), "greedy": greedy_section(), "hard": hard_section()}
Path(out_path).write_text(json.dumps(report, indent=1))
print(json.dumps(report, indent=1))
