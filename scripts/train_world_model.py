"""Train the navbench world-model agent's dynamics model and save its weights.

Pure Python -- no Isaac Sim needed (trains against the ``UnicycleProxyEnv``
proxy, not the real harness). Still run via ``<isaacsim>/python.sh`` because
that is the only interpreter in this environment with torch installed; it
does not import ``isaacsim``/launch Kit for a plain script like this one.

    PYTHONPATH=src <isaacsim>/python.sh scripts/train_world_model.py

Logs per-epoch train/val loss, the held-out dynamics-model RMSE check, and
the proxy-env closed-loop convergence-tick counts to TensorBoard under
``runs/navbench_world_model/tb/`` (view with
``tensorboard --logdir runs/navbench_world_model/tb``).
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from navbench.agents.world_model import (  # noqa: E402
    DEFAULT_WEIGHTS_PATH,
    evaluate_closed_loop,
    evaluate_dynamics_model,
    train_dynamics_model,
)

TB_LOGDIR = REPO_ROOT / "runs" / "navbench_world_model" / "tb"


def main() -> None:
    from torch.utils.tensorboard import SummaryWriter

    TB_LOGDIR.mkdir(parents=True, exist_ok=True)
    writer = SummaryWriter(log_dir=str(TB_LOGDIR))

    print(">>> [train_world_model] collecting proxy-env rollouts + training on CPU", flush=True)
    model, train_losses, val_losses = train_dynamics_model(
        num_episodes=2000, episode_length=20, epochs=60, batch_size=256
    )
    for epoch, (train_loss, val_loss) in enumerate(zip(train_losses, val_losses)):
        writer.add_scalar("dynamics_model/train_loss", train_loss, epoch)
        writer.add_scalar("dynamics_model/val_loss", val_loss, epoch)
    print(
        f">>> [train_world_model] train loss: epoch0={train_losses[0]:.5f} "
        f"epoch{len(train_losses)//2}={train_losses[len(train_losses)//2]:.5f} "
        f"final={train_losses[-1]:.5f}",
        flush=True,
    )
    print(
        f">>> [train_world_model] val loss:   epoch0={val_losses[0]:.5f} "
        f"epoch{len(val_losses)//2}={val_losses[len(val_losses)//2]:.5f} "
        f"final={val_losses[-1]:.5f}",
        flush=True,
    )

    model.save(DEFAULT_WEIGHTS_PATH)
    print(f">>> [train_world_model] saved weights to {DEFAULT_WEIGHTS_PATH}", flush=True)

    print(">>> [train_world_model] held-out dynamics-model RMSE check (fresh proxy episodes)", flush=True)
    distance_rmse_m, bearing_rmse_deg = evaluate_dynamics_model(model)
    print(
        f"    distance_rmse_m={distance_rmse_m:.4f} bearing_rmse_deg={bearing_rmse_deg:.3f}",
        flush=True,
    )
    writer.add_scalar("dynamics_model/held_out_distance_rmse_m", distance_rmse_m, 0)
    writer.add_scalar("dynamics_model/held_out_bearing_rmse_deg", bearing_rmse_deg, 0)

    print(">>> [train_world_model] closed-loop convergence check (full agent, proxy env)", flush=True)
    convergence_ticks = evaluate_closed_loop(model, num_trials=20, max_ticks=60)
    import numpy as np

    ticks_arr = np.asarray(convergence_ticks, dtype=np.float64)
    converged_frac = float(np.mean(ticks_arr < 60))
    mean_ticks = float(ticks_arr.mean())
    print(
        f"    {len(convergence_ticks)} trials, converged_fraction={converged_frac:.2f} "
        f"mean_ticks={mean_ticks:.1f} ticks={convergence_ticks}",
        flush=True,
    )
    writer.add_scalar("closed_loop/mean_convergence_ticks", mean_ticks, 0)
    writer.add_scalar("closed_loop/converged_fraction", converged_frac, 0)
    for i, ticks in enumerate(convergence_ticks):
        writer.add_scalar("closed_loop/convergence_ticks_per_trial", ticks, i)

    writer.flush()
    writer.close()
    print(f">>> [train_world_model] TensorBoard logs written to {TB_LOGDIR}", flush=True)


if __name__ == "__main__":
    main()
