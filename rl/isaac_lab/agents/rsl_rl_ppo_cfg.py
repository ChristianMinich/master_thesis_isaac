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

TerrainCoursePPORunnerCfg: plain MLP asymmetric actor-critic (no vision, single stage --
see terrain_course_env_cfg.py's docstring for why this task doesn't need obstacle_course's
teacher/student split), for the terrain-course task's from-scratch direct joint control.
Entropy/learning-rate match ObstacleCourseTeacherPPORunnerCfg's (not DoorNavPPORunnerCfg's)
since this is likewise learning locomotion from scratch, not steering a pretrained gait.

ObstacleCourseTeacherPPORunnerCfg / ObstacleCourseDistillationRunnerCfg: the two-stage
pipeline for obstacle_course_env_cfg's direct joint-actuator task (see that module's
docstring for why two stages -- matching the teacher-student pattern the vision-based
legged-locomotion literature actually uses, rather than training a realistic-sensors-only
policy directly with PPO):

  1. **Teacher** (`ObstacleCourseTeacherPPORunnerCfg`, pairs with
     `ObstacleCourseTeacherEnvCfg`): plain MLP actor-critic, both reading the privileged
     `critic` observation group -- no camera, no rendering, fast. A larger entropy
     coefficient and lower learning rate than the door-nav configs: learning locomotion
     from scratch (standing/walking/climbing, not just steering a pretrained gait) needs
     more exploration and more caution against destructively large policy updates early on.
  2. **Distillation** (`ObstacleCourseDistillationRunnerCfg`, pairs with
     `ObstacleCourseEnvCfg`): RSL-RL's `Distillation` algorithm/`DistillationRunner` (not
     `RslRlOnPolicyRunnerCfg`/`OnPolicyRunner` -- this one's already used elsewhere in
     Isaac Lab, see IsaacLab/.../locomotion/velocity/config/anymal_d/agents/
     rsl_rl_distillation_cfg.py). `student` is a CNN+MLP (RslRlCNNModelCfg, same shape as
     DoorNavVisionPPORunnerCfg's) reading "vision" (RGB+depth -- see
     obstacle_observations.py) alongside "actor"'s proprioception/LiDAR; `teacher` is a
     plain MLP with the *same architecture* as ObstacleCourseTeacherPPORunnerCfg's actor
     (required: the teacher's weights are loaded from that stage's checkpoint, via
     `train.py --stage distill --teacher_checkpoint <path>`, and the state_dict has to
     match shapes). No critic here -- distillation is supervised imitation of the
     teacher's actions, not RL, so there's no value function.
"""

from __future__ import annotations

from isaaclab.utils.configclass import configclass

from isaaclab_rl.rsl_rl import (
    RslRlCNNModelCfg,
    RslRlDistillationAlgorithmCfg,
    RslRlDistillationRunnerCfg,
    RslRlMLPModelCfg,
    RslRlOnPolicyRunnerCfg,
    RslRlPpoAlgorithmCfg,
    RslRlRNNModelCfg,
)

_OBS_GROUPS = {"actor": ["actor"], "critic": ["critic"]}
_VISION_OBS_GROUPS = {"actor": ["actor", "vision"], "critic": ["critic"]}
_TEACHER_OBS_GROUPS = {"actor": ["critic"], "critic": ["critic"]}
_DISTILL_OBS_GROUPS = {"student": ["actor", "vision"], "teacher": ["critic"]}

# Must match ObstacleCourseTeacherPPORunnerCfg's actor exactly -- the distillation
# teacher's weights are loaded from that stage's checkpoint (state_dict shapes must match).
_TEACHER_MLP_KWARGS = dict(hidden_dims=[256, 256, 128], activation="elu", obs_normalization=True)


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


@configclass
class TerrainCoursePPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """Single-stage MLP actor-critic for the terrain-course task. Pair with
    TerrainCourseEnvCfg."""

    num_steps_per_env = 24
    max_iterations = 2000
    save_interval = 50
    experiment_name = "go2_terrain_course"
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
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=5.0e-4,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class ObstacleCourseTeacherPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    """Stage 1: privileged MLP actor-critic, no camera. Pair with ObstacleCourseTeacherEnvCfg."""

    num_steps_per_env = 24
    max_iterations = 1500
    save_interval = 50
    experiment_name = "go2_obstacle_course_teacher"
    empirical_normalization = False
    obs_groups = _TEACHER_OBS_GROUPS

    actor = RslRlMLPModelCfg(
        **_TEACHER_MLP_KWARGS,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0),
    )
    critic = RslRlMLPModelCfg(**_TEACHER_MLP_KWARGS)
    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        entropy_coef=0.01,
        num_learning_epochs=5,
        num_mini_batches=4,
        learning_rate=5.0e-4,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class ObstacleCourseDistillationRunnerCfg(RslRlDistillationRunnerCfg):
    """Stage 2: CNN+MLP student (depth+LiDAR+proprioception) imitating the frozen,
    privileged teacher from stage 1. Pair with ObstacleCourseEnvCfg + train.py
    --stage distill --teacher_checkpoint <stage-1 model_*.pt>."""

    num_steps_per_env = 16  # camera rendering makes each step pricier; shorter rollouts (matches DoorNavVisionPPORunnerCfg)
    max_iterations = 1500  # imitating a working teacher converges faster than the from-scratch RL of stage 1
    save_interval = 50
    experiment_name = "go2_obstacle_course_distill"
    empirical_normalization = False
    obs_groups = _DISTILL_OBS_GROUPS

    student = RslRlCNNModelCfg(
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
    # init_std is irrelevant here (the teacher runs frozen/eval-only, and its weights are
    # overwritten entirely by the loaded checkpoint) -- 0.0 just signals "deterministic",
    # matching Isaac Lab's own AnymalDFlatDistillationRunnerCfg convention.
    teacher = RslRlMLPModelCfg(
        **_TEACHER_MLP_KWARGS,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=0.0),
    )
    algorithm = RslRlDistillationAlgorithmCfg(
        num_learning_epochs=2,
        learning_rate=1.0e-3,
        gradient_length=15,
    )
