"""Executable Isaac Lab implementations: two Go2 tasks, see train.py --task.

door_nav (door_nav_env_cfg.DoorNavEnvCfg): high-level PPO (RSL-RL) outputs [vx, vy, wz]
body-velocity commands; those are consumed by the project's existing Go2 flat-terrain
locomotion checkpoint (the same one isaac_unitree_starter/robots/go2/go2_controller.py
drives via Go2FlatTerrainPolicy) so no joint-level walking is relearned from scratch.

obstacle_course (obstacle_course_env_cfg.ObstacleCourseEnvCfg): PPO outputs the 12 joint
position targets directly (isaaclab.envs.mdp.JointPositionActionCfg) -- standing, walking,
and climbing over/around real obstacles (a slalom, a step-over barrier, a ramp climb) are
all trained from scratch, with reaching a door at the end as the navigational objective.
"""
