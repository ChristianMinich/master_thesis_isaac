"""Headless smoke test for `modules/symmetry.py`'s `compute_symmetric_states` -- builds
the real go2_obstacle_v1 env, steps it with random actions so joint/height_scan values
are non-trivial, and checks the mirror transform is a real involution with the expected
shape/identity properties. Not a pytest file -- run directly with isaacsim's python.sh.
"""

from __future__ import annotations

import sys

sys.path.insert(0, "/home/deepspace/Dokumente/dettler/master_thesis_isaac/src")

from isaaclab.app import AppLauncher

app_launcher = AppLauncher(headless=True, experience="/home/deepspace/Dokumente/dettler/IsaacLab/apps/isaaclab.python.headless.kit")
simulation_app = app_launcher.app

import torch  # noqa: E402
from isaaclab.envs import ManagerBasedRLEnv  # noqa: E402
from tensordict import TensorDict  # noqa: E402

from go2_paradigms.env.go2_obstacle_env_cfg import Go2ObstacleEnvCfg_PLAY  # noqa: E402
from go2_paradigms.modules.symmetry import compute_symmetric_states  # noqa: E402


def main() -> None:
    cfg = Go2ObstacleEnvCfg_PLAY()
    cfg.scene.num_envs = 8
    cfg.sim.device = "cpu"
    env = ManagerBasedRLEnv(cfg=cfg)
    obs, extras = env.reset()

    torch.manual_seed(0)
    for _ in range(5):
        actions = torch.randn(cfg.scene.num_envs, env.action_manager.total_action_dim, device=env.device) * 0.5
        obs, rew, terminated, truncated, extras = env.step(actions)
    print("[smoke] stepped env with random actions, policy_scan shape:", obs["policy_scan"].shape, flush=True)

    td = TensorDict({"policy_scan": obs["policy_scan"], "critic": obs["critic"]}, batch_size=[cfg.scene.num_envs])
    actions = torch.randn(cfg.scene.num_envs, 12)

    obs_aug, actions_aug = compute_symmetric_states(env, obs=td, actions=actions)
    n = cfg.scene.num_envs
    assert obs_aug["policy_scan"].shape == (4 * n, 682), obs_aug["policy_scan"].shape
    assert obs_aug["critic"].shape == (4 * n, 263), obs_aug["critic"].shape
    assert actions_aug.shape == (4 * n, 12), actions_aug.shape
    print("[smoke] shapes OK", flush=True)

    original, lr, fb, diag = obs_aug["policy_scan"].split(n, dim=0)
    assert torch.equal(original, td["policy_scan"]), "block 0 must be an exact copy of the input"
    print("[smoke] block 0 == original OK", flush=True)

    # critic key must be a verbatim tile (this project doesn't mirror it, matching
    # Isaac Lab's own ANYmal reference implementation's scope).
    c0, c1, c2, c3 = obs_aug["critic"].split(n, dim=0)
    for c in (c1, c2, c3):
        assert torch.equal(c, td["critic"]), "critic key should be a verbatim repeat, not mirrored"
    print("[smoke] critic verbatim-tile OK", flush=True)

    # involution: mirroring left-right twice must recover the original exactly.
    obs_lr_only, _ = compute_symmetric_states(env, obs=TensorDict({"policy_scan": lr}, batch_size=[n]), actions=None)
    lr_of_lr = obs_lr_only["policy_scan"].split(n, dim=0)[1]
    assert torch.allclose(lr_of_lr, original, atol=1e-5), "left-right mirror must be its own inverse"
    print("[smoke] left-right involution OK", flush=True)

    obs_fb_only, _ = compute_symmetric_states(env, obs=TensorDict({"policy_scan": fb}, batch_size=[n]), actions=None)
    fb_of_fb = obs_fb_only["policy_scan"].split(n, dim=0)[2]
    assert torch.allclose(fb_of_fb, original, atol=1e-5), "front-back mirror must be its own inverse"
    print("[smoke] front-back involution OK", flush=True)

    # diagonal must equal front-back(left-right(x)) AND left-right(front-back(x)) (commute).
    obs_fb_of_lr, _ = compute_symmetric_states(env, obs=TensorDict({"policy_scan": lr}, batch_size=[n]), actions=None)
    fb_of_lr = obs_fb_of_lr["policy_scan"].split(n, dim=0)[2]
    assert torch.allclose(fb_of_lr, diag, atol=1e-5), "diagonal must equal front-back(left-right(x))"
    print("[smoke] diagonal == fb(lr(x)) OK", flush=True)

    # sanity: the transform is not a no-op (values actually move/flip).
    assert not torch.allclose(lr, original), "left-right mirror should actually change joint/height_scan values"
    assert not torch.allclose(fb, original), "front-back mirror should actually change joint/height_scan values"
    print("[smoke] non-trivial transform OK", flush=True)

    # action mirror: same involution property.
    lr_act, fb_act, diag_act = actions_aug.split(n, dim=0)[1:]
    _, lr_act_of_lr_act = compute_symmetric_states(env, obs=None, actions=lr_act)
    assert torch.allclose(lr_act_of_lr_act.split(n, dim=0)[1], actions, atol=1e-5)
    print("[smoke] action left-right involution OK", flush=True)

    env.close()
    print("[smoke] ALL CHECKS COMPLETED", flush=True)


if __name__ == "__main__":
    main()
    simulation_app.close()
