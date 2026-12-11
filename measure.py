"""Does the gist brake turn grooves into circles? LilBuddy thinks on its own, unattended, with the brake off and on,
from the same fresh start and the same random seeds, and each run is scored (buddy/circles.py).

    python measure.py                         # 2 seeds x (brake off, brake on) x 120 thoughts; GPU: about 40 min
    python measure.py --thoughts 60 --seeds 1 # quicker
    python measure.py --smoke                 # plumbing check, tiny random model

Prediction (FieldAndTheNeuron D4): with the brake on, fewer and shorter grooves, more returns to earlier topics,
and returns go preferably to topics similar to the one it left (order percentile above 0.5).
Writes results/measure_<time>.json.
"""
import argparse
import json
import os
import shutil
import time

import torch

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--thoughts", type=int, default=120)
    ap.add_argument("--seeds", type=int, default=2)
    ap.add_argument("--pack", default="")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--smoke", action="store_true")
    a = ap.parse_args()
    from buddy.brain import load, from_pack
    from buddy.mind import Mind, Config
    from buddy.circles import score
    if a.smoke:
        from buddy import smoke
        model, tok, p = smoke.setup()
        brain = from_pack(p, model, tok, say=lambda s: None)
    else:
        brain = load(a.pack, a.device, "bfloat16" if a.device.startswith("cuda") else "float32")
    work = os.path.join(HERE, "state_measure")
    runs = []
    for seed in range(a.seeds):
        for brake in (False, True):
            cfg = Config()
            cfg.brake, cfg.speak, cfg.pace = brake, False, 0.0
            if a.smoke:
                cfg.chunk, cfg.imagine, cfg.max_chunks, cfg.reply_tokens = 10, 6, 3, 12
            elif a.device == "cpu":
                cfg.chunk, cfg.imagine, cfg.notebook_tokens = 32, 16, 400
            d = os.path.join(work, f"seed{seed}_brake{int(brake)}")
            shutil.rmtree(d, ignore_errors=True)
            torch.manual_seed(seed)
            mind = Mind(brain, cfg, d, say=lambda s: None)
            t0 = time.time()
            for i in range(a.thoughts):
                mind.step()
                if (i + 1) % 20 == 0:
                    print(f"  seed {seed} brake {'on ' if brake else 'off'}: {i + 1}/{a.thoughts} thoughts "
                          f"({time.time() - t0:.0f} s)", flush=True)
            texts = ["".join(t for t, _ in th["tokens"]) for th in mind.thoughts]
            sc = score(torch.stack(mind.gists).numpy(), texts)
            sc["brake_share"] = round(sum(1 for th in mind.thoughts if th.get("brake")) / max(len(mind.thoughts), 1), 3)
            sc["threads"] = len(mind.threads)
            runs.append({"seed": seed, "brake": brake, "score": sc})
            print(f"seed {seed} brake {'on ' if brake else 'off'}: {json.dumps(sc)}", flush=True)

    def avg(brake, key, sub=None):
        vals = [(r["score"][sub][key] if sub else r["score"][key]) for r in runs if r["brake"] == brake]
        vals = [v for v in vals if v is not None]
        return None if not vals else round(sum(vals) / len(vals), 3)
    rows = [("mean sameness", "mean_sameness", None), ("groove share (same > 0.9)", "groove_share", None),
            ("longest groove (thoughts)", "longest_groove", None), ("distinct 4-grams", "distinct_4grams", None),
            ("topics (tau 0.8)", "topics", "tau0.8"), ("switches", "switches", "tau0.8"),
            ("returns", "returns", "tau0.8"), ("mean dwell", "mean_dwell", "tau0.8"),
            ("order percentile (0.5 = none)", "order_percentile", "tau0.8"), ("brake used (share)", "brake_share", None)]
    print(f"\n{'':32s}{'brake off':>12s}{'brake on':>12s}")
    summary = {}
    for name, key, sub in rows:
        off, on = avg(False, key, sub), avg(True, key, sub)
        summary[name] = {"off": off, "on": on}
        print(f"{name:32s}{str(off):>12s}{str(on):>12s}")
    os.makedirs(os.path.join(HERE, "results"), exist_ok=True)
    out = os.path.join(HERE, "results", time.strftime("measure_%Y%m%d_%H%M.json"))
    with open(out, "w") as f:
        json.dump({"args": vars(a), "runs": runs, "summary": summary}, f, indent=1)
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
