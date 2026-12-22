# Next steps: JEPA vs DreamerV3-style model vs VLA

State on 22 December 2026. Goal: a very short side-by-side video of the Go2 doing the same task with
different models, plus success rates from identical starts.

## 1. What a clone does not contain

Git holds the code and the demo videos. These are ignored by git and exist only on the Windows PC:

| What | Where on the PC | Size | Without it |
|---|---|---|---|
| Trained models | `runs/multimodal_world_model/` | 330 MB | Retrain (sections 4 and 5) |
| Lab scan, converted | `assets/environment/vr_lab.usdc` and `.jpg` | 53 MB | The `vr_lab` scene does not load |
| Terrain training data | `data/episodes/world_model/` | 12 GB | Record again to retrain the terrain models |
| Lab training data | `F:/isaac6/recordings/world_model/vr_lab/` | 16 GB | Record again |
| Isaac environment | `F:/isaac6/env` | - | Install (section 2) |
| SmolVLA environment | `F:/isaac6/vla-env` | - | Install (section 2) |

**Continuing on the same PC, in the same folder:** everything is there. Go to section 3.

**New clone or new PC:** copy at least the first two rows to the same relative paths, then do section 2.
The scan can also be rebuilt from the Artec export with `scripts/convert_scan.py`.

## 2. Setup on a new machine

Needs an NVIDIA RTX GPU, [uv](https://docs.astral.sh/uv/), and internet access (Isaac assets and the
walking gait are downloaded on first use). All commands are for Git Bash, run from the repo root.

```bash
# Isaac Sim (setting OMNI_KIT_ACCEPT_EULA later accepts NVIDIA's licence)
uv venv --python 3.12 F:/isaac6/env
uv pip install --python F:/isaac6/env/Scripts/python.exe --index-strategy unsafe-best-match \
  --extra-index-url https://pypi.nvidia.com --extra-index-url https://download.pytorch.org/whl/cu128 \
  "isaacsim[all,extscache]==6.0.1.0" "torch==2.11.0+cu128" "torchvision==0.26.0+cu128" \
  opencv-python-headless tensorboard imageio-ffmpeg scipy pytest

# SmolVLA: separate, because its packages could clash with Isaac's
uv venv --python 3.12 F:/isaac6/vla-env
uv pip install --python F:/isaac6/vla-env/Scripts/python.exe --torch-backend cu128 "lerobot[smolvla]==0.7.1"
```

The Isaac install command was only checked with a dry run, not with a full fresh install.
`ENVIRONMENT.lock.md` describes the older Linux machine, not this setup.

If you use other folders, change the paths below and set `VLA_PYTHON` (Python of the SmolVLA
environment) and `HF_HOME` (model download folder). Demo videos use the fonts in `C:/Windows/Fonts`.

## 3. At the start of every session

```bash
export OMNI_KIT_ACCEPT_EULA=YES PYTHONUNBUFFERED=1 PYTHONUTF8=1
P=F:/isaac6/env/Scripts/python.exe          # Isaac Sim
V=F:/isaac6/vla-env/Scripts/python.exe      # SmolVLA
R=isaac_unitree_starter/world_model_rollout.py
REC=F:/isaac6/recordings                    # needs a lot of space: about 20 MB per simulated second

PYTHONPATH=src $P -m pytest tests/navbench tests/go2_paradigms        # 107 passed, 3 skipped
```

In a second terminal, so that `wait` below does not wait for it (then open http://127.0.0.1:6006):

```bash
F:/isaac6/env/Scripts/python.exe -m tensorboard.main --logdir runs --port 6006
```

**Run at most about 4 simulators at once, and no training beside them.** Nine simulators plus one
training run stalled an RTX 5090.

## 4. Where things stand

| Part | State |
|---|---|
| Terrain course, DreamerV3-style | Trained. Earlier test: 7 of 10 goals, scripted driver 5 of 10 |
| Terrain course, JEPA | Trained, drives. Comparison unfinished |
| Lab (`vr_lab`) world model | Not trained. About 12.5 minutes of clean recordings are ready |
| Room world model | Trained on recordings with a floor bug, now fixed. **Record and train again** |
| Recording VLA demonstrations | Works. 2-run trial: 1 goal, 1 stuck |
| `scripts/train_smolvla.py`, `scripts/smolvla_server.py`, `isaac_unitree_starter/vla_client.py` | **Never run. Expect bugs** |

Partial terrain comparison, too few runs to conclude anything: DreamerV3-style 3 goals and 1 fall,
JEPA 2 goals and 1 fall. The planned 10 runs per model should be started from scratch.

Older room success rates (17/20 and 16/20) are invalid because of the floor bug.

## 5. Steps

### Step 1: JEPA vs DreamerV3-style on the terrain course

Ten runs per model, with the same starts for both:

```bash
M=runs/multimodal_world_model
for s in 101 102; do
  $P $R --headless --scene terrain_course --driver world_model --episodes 5 --seed $s --discard \
    --data-dir $REC/eval_rssm --checkpoint $M/terrain_course/model.pt      > $M/cmp_rssm_$s.log 2>&1 &
  $P $R --headless --scene terrain_course --driver world_model --episodes 5 --seed $s --discard \
    --data-dir $REC/eval_jepa --checkpoint $M/terrain_course_jepa/model.pt > $M/cmp_jepa_$s.log 2>&1 &
done; wait
grep -oE '"outcome": "[a-z]*"' $M/cmp_*.log | sort | uniq -c
```

Use the logs for the scores: in TensorBoard both models write to the same
`terrain_course/tb/rollout_world_model_seed*` runs.

### Step 2: the short side-by-side video

`demo_videos/terrain_course.mp4` already shows the DreamerV3-style model: the last 14 s of the third run
with seed 103. Film JEPA with the same seed, cut out its third run, then join the two:

```bash
$P $R --headless --scene terrain_course --driver world_model --episodes 3 --seed 103 --discard \
  --checkpoint $M/terrain_course_jepa/model.pt --data-dir $REC/eval_jepa --video $REC/demo/terrain_jepa.mp4

FF=$($P -c "import imageio_ffmpeg as f; print(f.get_ffmpeg_exe().replace(chr(92), '/'))")
START=50        # where the JEPA clip starts, in seconds: see below
"$FF" -i demo_videos/terrain_course.mp4 -ss $START -i $REC/demo/terrain_jepa.mp4 -filter_complex \
  "[0:v]scale=960:-2,tpad=stop_mode=clone:stop_duration=30[a];[1:v]scale=960:-2,tpad=stop_mode=clone:stop_duration=30[b];[a][b]hstack" \
  -t 14 demo_videos/jepa_vs_dreamer.mp4
```

In the film, every run takes its printed `duration_s` plus 2.8 s, so the third run starts at the sum of
the first two. The existing clip starts 6.3 s into its run; add the same 6.3 s so both sides are in step.
If JEPA needs longer, film both models again and show the whole run.

### Step 3: world models for the lab

```bash
for m in rssm jepa; do
  $P scripts/train_multimodal_world_model.py --scene vr_lab --model $m --data-dir $REC/world_model --steps 3000
done
```

To record the training data again, or to add more (use a new seed each time):

```bash
for s in 41 42 43 44; do
  $P $R --headless --scene vr_lab --driver explore --random-goals --episodes 300 --minutes 14 \
    --max-episode-s 40 --seed $s --data-dir $REC/world_model &
done
```

For the room, use `--scene room` in both commands. For the terrain course, leave out `--random-goals`
and add `--spawn-along-course`.

### Step 4: VLA demonstrations in the lab

The scripted driver walks to random objects by prompt. `--perturb` pushes it off course now and then,
so the VLA also learns to recover.

```bash
for s in 501 502 503 504; do
  $P $R --headless --scene vr_lab --driver seek --random-prompts train --perturb \
    --episodes 60 --seed $s --data-dir $REC/vla &
done
```

Aim for at least 150 successful runs; the trainer skips the others. If many runs end as `stuck`, look
at that first.

### Step 5: fine-tune SmolVLA

Start with a short run to find bugs, then the full one. Curves appear in TensorBoard under `vla/`.

```bash
$V scripts/train_smolvla.py --scene vr_lab --data-dir $REC/vla --steps 50 --eval-interval 25 --run-name smoke
$V scripts/train_smolvla.py --scene vr_lab --data-dir $REC/vla
```

Check two things in the output:
- The held-out error should be clearly below the printed error of "always sending the mean command".
- The error with a wrong prompt should be higher than with the right one. If not, the VLA ignores the text.

### Step 6: compare all models in the lab

The same seed gives every driver the same starts and prompts. `test` uses wording the VLA never saw.

```bash
L="--headless --scene vr_lab --random-prompts test --episodes 10 --seed 900 --discard --data-dir $REC/eval_lab"
$P $R $L --driver seek
$P $R $L --driver world_model --checkpoint $M/vr_lab/model.pt
$P $R $L --driver world_model --checkpoint $M/vr_lab_jepa/model.pt
$P $R $L --driver vla
```

Add `--video FILE.mp4` to film, then join the clips as in step 2.

### Later

- Find objects with the camera instead of using the simulator's labels.
- Decide whether the original room demo should measure 1.0 m from the object's surface (as the spec
  says) instead of from its centre.

## 6. What to say when presenting the results

- **The VLA has the harder task.** It gets only the camera image, the prompt and the robot's tilt. The
  world models are given the goal position and a route around the furniture by the simulator.
- The simulator also ends a run when the robot reaches the goal, for every model.
- The VLA is trained and tested in the same lab. Only the starts and the wording are new, so the result
  says nothing about unknown rooms.
- The walking gait uses the simulator's exact ground heights, for every model.
- "DreamerV3-style" and "JEPA" (after LeWorldModel) are our own versions, not the published models.
- The older "VLA" in `src/navbench` is a small network and not a real VLA.
