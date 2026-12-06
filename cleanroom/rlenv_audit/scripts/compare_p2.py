"""Part 2 comparison: our x86 file vs the committed one (same model), per the task's step 5.
    python compare_p2.py OURS.jsonl.gz COMMITTED.jsonl.gz   (from the paper folder)"""
import gzip, json, sys
from collections import defaultdict
import numpy as np
sp = {r["id"]: r["spec"] for r in map(json.loads, open("rl_env/variants/variants.jsonl"))}
def load(p): return [json.loads(l) for l in gzip.open(p, "rt")]
def table(L):
    by = defaultdict(list); gr = {}
    for x in L:
        (by[x["variant"]].append(x["reward"]) if not x["greedy"] else gr.__setitem__(x["variant"], x["reward"]))
    cells = defaultdict(list)
    for v, rs in by.items(): cells[(sp[v]["normalization"], sp[v]["next_features"])].append(rs)
    out = {}
    for k, rss in sorted(cells.items()):
        out["%s/%s" % k] = dict(variants=len(rss), solved_all8=sum(all(r == 1.0 for r in rs) for rs in rss),
                                any_at_1=sum(any(r == 1.0 for r in rs) for rs in rss),
                                mean=round(float(np.mean([np.mean(rs) for rs in rss])), 4),
                                at1=round(float(np.mean([r == 1.0 for rs in rss for r in rs])), 4))
    cut = float(np.mean([x["finish"] == "length" for x in L if not x["greedy"]]))
    cut_all = float(np.mean([x["finish"] == "length" for x in L]))
    collapse = float(np.mean([len(set([round(r, 12) for r in by[v]] + [round(gr[v], 12)])) == 1 for v in by]))
    return dict(cells=out, cut_off_samples=cut, cut_off_all_rows=cut_all, variants_all9_same_reward=collapse), gr
a, ga = table(load(sys.argv[1])); b, gb = table(load(sys.argv[2]))
same = np.mean([abs(ga[v] - gb[v]) <= 1e-9 for v in gb])
print(json.dumps({"ours": a, "committed": b, "share_variants_greedy_reward_equal": float(same),
                  "variants_greedy_differ": sorted((v, round(gb[v], 4), round(ga[v], 4)) for v in gb if abs(ga[v] - gb[v]) > 1e-9)}, indent=1))
