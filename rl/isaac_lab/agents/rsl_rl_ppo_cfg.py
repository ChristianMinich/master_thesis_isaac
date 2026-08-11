"""RSL-RL PPO runner configs.

DoorNavPPORunnerCfg: MLP actor-critic, asymmetric via obs_groups (actor sees the
"actor" onboard obs group, critic additionally sees "critic"'s privileged group).

DoorNavRecurrentPPORunnerCfg: same, with an LSTM trunk on both actor and critic --
use this if the task benefits from memory (e.g. reasoning through brief LiDAR/sensor
occlusion right at the doorway).

DoorNavVisionPPORunnerCfg: actor is a CNN+MLP (RslRlCNNModelCfg) reading the "vision"
RGB group alongside "actor"'s proprioception/LiDAR; critic stays a plain MLP on the
privileged "critic" group only (an oracle critic gains nothing from pixels it doesn't
need). Pair with door_nav_env_cfg.DoorNavVisionEnvCfg.
"""

from __future__ import annotations

from isaaclab.utils.configclass import configclass

from isaaclab_rl.rsl_rl import (
    RslRlCNNModelCfg,
    RslRlMLPModelCfg,
    RslRlOnPolicyRunnerCfg,
    RslRlPpoAlgorithmCfg,
    RslRlRNNModelCfg,
)

_OBS_GROUPS = {"actor": ["actor"], "critic": ["critic"]}
_VISION_OBS_GROUPS = {"actor": ["actor", "vision"], "critic": ["critic"]}


@configclass
class DoorNavPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    max_iterations = 1000
    save_interval = 50
    experiment_name = "go2_door_nav"
    empirical_normalization = False
    obs_groups = _OBS_GROUPS

    actor = RslRlMLPModelCfg(
        hidden_dims=[256, 256, 128],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0),
    )
    critic = RslRlMLPModelCfg(
        hidden_dims=[256, 256, 128],
        activation="elu",
        obs_normalization=True,
    )
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.005,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class DoorNavRecurrentPPORunnerCfg(DoorNavPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()

        self.experiment_name = "go2_door_nav_recurrent"
        self.actor = RslRlRNNModelCfg(
            hidden_dims=[128, 128],
            activation="elu",
            obs_normalization=True,
            distribution_cfg=RslRlRNNModelCfg.GaussianDistributionCfg(init_std=1.0),
            rnn_type="lstm",
            rnn_hidden_dim=128,
            rnn_num_layers=1,
        )
        self.critic = RslRlRNNModelCfg(
            hidden_dims=[128, 128],
            activation="elu",
            obs_normalization=True,
            rnn_type="lstm",
            rnn_hidden_dim=128,
            rnn_num_layers=1,
        )


@configclass
class DoorNavVisionPPORunnerCfg(DoorNavPPORunnerCfg):
    def __post_init__(self):
        super().__post_init__()

        self.experiment_name = "go2_door_nav_vision"
        self.num_steps_per_env = 16  # camera rendering makes each step pricier; shorter rollouts
        self.obs_groups = _VISION_OBS_GROUPS
        self.actor = RslRlCNNModelCfg(
            hidden_dims=[256, 128],
            activation="elu",
            obs_normalization=True,
            distribution_cfg=RslRlCNNModelCfg.GaussianDistributionCfg(init_std=1.0),
            cnn_cfg=RslRlCNNModelCfg.CNNCfg(
                output_channels=[16, 32, 32],
                kernel_size=[5, 3, 3],
                stride=[2, 2, 1],
                activation="elu",
            ),
        )
