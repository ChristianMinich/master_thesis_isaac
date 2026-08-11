"""Executable Isaac Lab implementation: Go2 door-navigation-and-positioning task.

High-level PPO (RSL-RL) outputs [vx, vy, wz] body-velocity commands; those are
consumed by the project's existing Go2 flat-terrain locomotion checkpoint
(the same one isaac_unitree_starter/robots/go2/go2_controller.py drives via
Go2FlatTerrainPolicy) so no joint-level walking is relearned from scratch.
"""
