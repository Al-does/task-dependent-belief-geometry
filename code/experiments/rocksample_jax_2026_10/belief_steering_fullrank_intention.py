"""Full-rank intention readout and late-start persistence check for RockSample r7.

Reproduces the full-rank (rank=128) ``decode_steer`` and late-start ``relative``
(leads 0 and 8) persistence measurements from ``belief_steering_intention.py``.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np

from experiments.rocksample_jax_2026_10 import belief_probe as bp
from experiments.rocksample_jax_2026_10 import belief_steering_cf as cf
from experiments.rocksample_jax_2026_10 import belief_steering_cf_confirm as confirm
from experiments.rocksample_jax_2026_10 import belief_steering_continuation as continuation
from experiments.rocksample_jax_2026_10 import belief_steering_intention as intent
from experiments.rocksample_jax_2026_10.belief_steering_cf_explore import DIRECTIONS

RANK = 128
LEADS = (0, 8)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--agent", type=int, required=True)
    parser.add_argument("--update", type=int, required=True, choices=(29, 316))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--fit-episodes", type=int, default=512)
    parser.add_argument("--episodes", type=int, default=1024)
    parser.add_argument("--trace-episodes", type=int, default=256)
    args = parser.parse_args()

    mapping = continuation.mappings()[args.agent]
    params, env, spec, provenance = continuation.load(mapping, args.update)
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / f"intention_agent{args.agent}_update{args.update}.json"

    start = time.time()
    train = intent.dataset(spec, env, params, args.fit_episodes, confirm.FIT_SEED)
    test = intent.dataset(spec, env, params, args.fit_episodes, intent.TEST_SEED)
    _, models = intent.probes(train, test, env.k + 1)
    fitted = cf.fit(spec, env, params, args.fit_episodes, confirm.FIT_SEED, ranks=(1, 2, 4, 128))
    horizon = env.episode_length

    state = dict(
        agent=args.agent,
        update=args.update,
        run=mapping["source_run"],
        seed_index=mapping["seed"],
        checkpoint_sha256=provenance["sha256"],
        protocol=dict(site=confirm.SITE_NAMES[confirm.SITE], rank=RANK, strength=confirm.STRENGTH),
        fit_seed=confirm.FIT_SEED,
        test_seed=intent.TEST_SEED,
        eval_seed=intent.EVAL_SEED,
        fit_episodes=args.fit_episodes,
        episodes=args.episodes,
        trace_episodes=args.trace_episodes,
        revision=bp.revision(bp.ROOT),
        cells={},
    )

    steer_opts = confirm.steer(rank=RANK)
    for rock in range(env.k):
        for good, direction in DIRECTIONS:
            zero = cf.intervention(fitted, rock, good)
            iv = cf.intervention(fitted, rock, good, **steer_opts)
            full = intent.run(
                spec, env, params, iv, rock=rock, good=good, episodes=args.trace_episodes, trace=True
            )
            decode_steer, _ = intent.decode(models, full, rock, env.k)
            cell_out = dict(decode_steer=decode_steer, relative={})
            if good:
                base = intent.run(
                    spec, env, params, zero, rock=rock, good=good, episodes=args.episodes
                )
                target_step = intent.first(base["picked_steps"][:, :, rock])
                for lead in LEADS:
                    eligible = (target_step < horizon) & (target_step >= lead)
                    onset = np.where(eligible, target_step - lead, horizon)
                    steered = intent.run(
                        spec, env, params, iv, rock=rock, good=good, episodes=args.episodes, onset=onset
                    )
                    cell_out["relative"][str(lead)] = intent.outcome(base, steered, eligible, onset, rock, env)
            state["cells"][f"{rock}|{direction}"] = cell_out
            path.write_text(json.dumps(state, allow_nan=False) + "\n")
            print(f"[intent a{args.agent} u{args.update}] rock {rock} {direction} done {time.time() - start:.0f}s", flush=True)
    print(f"[intent a{args.agent} u{args.update}] COMPLETE {path}", flush=True)


if __name__ == "__main__":
    main()
