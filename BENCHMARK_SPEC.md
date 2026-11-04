# Benchmark Specification: Simulation Environment and Variables

28 Oct 2026 · @Chris

## Purpose and traceability

The benchmark asks whether a candidate approach can do what operators ask of inspection robots: reach a named asset, capture a usable view of it, stay safe, and keep working when the site changes. Every variable below traces to a need code (C1–C9) and to field cases in `case_studies_inspection.xlsx` (IDs such as NU-04).

Four findings from the 55 cases shape the design:

- Operators inspect fixed, registered assets. All 47 industry cases use teleoperation, taught routes or scheduled missions to known points. Success is therefore a usable view of the right asset, not just arriving near it (C3).
- Long deployments fail in software and perception, not in the legs. AutoInspect logged 25 and 16 interventions over 49 and 35 days, mostly localisation and process faults (NU-04). The benchmark measures interventions and long runs, and freezes locomotion as a shared base (C6, C9).
- Site change is the main cost driver. Setups did not transfer one-to-one between plants (OG-05), a Chinese robot had to be re-tuned for Singapore (PU-07), and each substation needs its own model (PU-04). Unseen layouts and perturbations are core conditions (C5).
- No industry case uses semantic object search. The best real-world result is 83% success in homes (RS-02). The benchmark targets that gap: object navigation in industrial sites.

Method chain for SQ2: structured literature review and case analysis → coded needs (C1–C9) → measurable criteria → simulation benchmark. This is the multi-method basis your supervisor asked for.

## Task: inspection object navigation

The Go2 starts at a random pose in an industrial site and is told which asset to inspect. It must stop where its camera captures a usable view of that asset, within a time and energy budget, without falling or colliding.

### Two task modes

1. **Single goal.** One target per episode. Comparable to standard ObjectNav results in the literature.
2. **Inspection round.** Five targets in sequence in the same site, with no reset between them, like a patrol (MF-01, PU-12). This tests memory, since GOAT rose from about 60% success on the first goal to about 90% on goals 5–10 (RS-02). It also tests drift over time, which caused most AutoInspect interventions (NU-04).

### How the goal is given

| Goal type | Example | Evidence | Priority |
|---|---|---|---|
| Asset category | "fire extinguisher", "pressure gauge" | Standard ObjectNav; safety-equipment checks (PU-06, RS-03) | Must |
| Asset tag (one instance) | "gauge PI-104", read from a tag plate on the asset | Operators register assets by ID (OG-02, OG-07) | Must |
| Image of the target | A photo of the asset | 86.4% success in GOAT (RS-02) | Should |
| Language description | "the gauge on the pump next to the blue cabinet" | 68.2% in GOAT; natural-language tasking (PU-10) | Could |

### Success is defined at two levels

- **Navigation success** keeps results comparable with the literature. The robot calls STOP within 1.0 m of the target's surface and the target is in the camera view. This follows the ObjectNav evaluation recommendations of Batra et al. 2020.
- **Inspection success** is the primary measure. It requires navigation success plus three things: the right instance (for tag goals); the target face fills at least a minimum pixel height in the image; and the viewing angle is within 45° of the face. Gauge-reading accuracy (PU-03) and a display unreadable from a low angle (MF-08) are why.

An episode ends on STOP, a fall, or an exceeded time or energy budget. The pixel threshold and budgets are set in a pilot run (see Experimental protocol).

## Simulation stack, robot and sensors

Use Isaac Lab 3.0.0 on Isaac Sim 6.2 with the Go2 asset and one frozen locomotion policy shared by all approaches. The approaches under test differ only above the velocity-command interface, so the benchmark compares navigation, not walking.

The approach under test sees only sensor data and outputs velocity commands. The evaluator uses ground truth to score each episode and never feeds back into the policy.

| Component | Choice | Why |
|---|---|---|
| Simulator | Isaac Lab v3.0.0 on Isaac Sim 6.2; Python 3.12, PyTorch 2.11, CUDA 13.0 | Current stable release. Pin it in a container and write the versions into every result file |
| Physics | Isaac Sim PhysX for all runs; Newton (MuJoCo-Warp) as a cross-engine check of the locomotion layer | Both ship with 3.0.0; a sim-to-sim check is a cheap robustness gate |
| Renderer | Isaac Sim RTX for evaluation; OVRTX or the Newton Warp renderer for faster training where image quality allows | Evaluation needs realistic light, dark scenes and haze (CI-04, MN-01) |
| Robot | Unitree Go2 asset shipped with Isaac Lab | Go2 velocity tasks are listed in the Isaac Lab environments (Isaac-Velocity-Rough-Unitree-Go2-v0); check the task name in 3.0 |
| Locomotion | One PPO rough-terrain velocity policy, trained once and frozen | Same two-level design as NaVILA; field failures came from software and perception, not legs (NU-04) |
| Command interface | High-level output = (vx, vy, ωz) plus STOP; speed capped at 0.8 m/s | 0.8 m/s is the speed reported in the Xiong'an tunnel (PU-08); NaVILA uses 0.5 m/s forward steps |

### Sensors

| Sensor | Real Go2 | In simulation |
|---|---|---|
| Front RGB camera | HD wide-angle; resolution and field of view not published in the spec sheet | Camera with resolution and field of view measured on your unit |
| 4D LiDAR (Unitree L1) | 360° × 90° field of view, 0.05 m minimum range; point clouds at 15 Hz (NaVILA) | Ray-caster LiDAR; 2.5D height map for the locomotion policy, as in NaVILA |
| IMU, joint encoders, odometry | Standard | With noise and an odometry drift model, to reproduce localisation failures (PU-08, RS-01) |
| Depth camera | Not in the stock specs | Optional add-on, tested as a separate sensor configuration |
| Ground truth | — | Object poses and segmentation, used only to score success; never given to the policy |

Two sensor configurations are compared: stock (RGB, LiDAR, IMU, odometry) and extended (stock plus depth).

Go2 limits to model. About 15 kg, about 16 cm maximum step, 40° maximum slope, 15,000 mAh battery with 2–4 h rated runtime, and an optional Jetson Orin (40–100 TOPS) for onboard compute. A Go1 lasted about 30 min in heavy field use (CI-06), so the energy budget uses measured consumption, not the rated runtime.

## Scene families and target objects

Build four scene families, each modelled on the case sites, from modular asset kits with a seeded layout generator. No existing benchmark covers industrial object navigation in Isaac Sim. IndustryNav uses Unity warehouses and point goals. OmniNavBench has ObjectNav and a quadruped across 170 environments, but no industrial scenes are named.

| Family | Modelled on | Layout | Main challenge tested | Priority |
|---|---|---|---|---|
| F1 Plant room | AB InBev, Wacker, Brabant Water, J-POWER (MF-01, OG-05, PU-06, PU-12) | One or two halls with pipe racks, pumps, cabinets, narrow aisles | Clutter; many look-alike instances | Must |
| F2 Utility tunnel | Xiong'an, SP Group, UK Power Networks, Zurich sewers (PU-08, PU-07, PU-02, CI-04) | Long narrow corridor, repeated sections, side niches, low light | Localisation in repetitive spaces; long distances; energy | Must |
| F3 Factory floor | Cargill, Ford Valencia, Novo Nordisk, Turner (MF-02, MF-03, MF-04, CI-01) | Open hall plus side rooms, doors, racks, walking people and forklifts | Doors, moving agents, layout change | Must |
| F4 Multi-level module | PETRONAS, Chevron Ghent, Equinor K-Lab (OG-01, OG-04, OG-06) | Two levels, stairs within the Go2 step limit, grated floors | Stairs and level change | Could |

Each family gets 40 seeded layouts: 25 for training, 5 for validation and 10 held out for testing.

### Target objects

| Category | Must be visible at stop | Case evidence | Families |
|---|---|---|---|
| Analog pressure gauge | Dial face | OG-01, PU-01, PU-03, PU-06, PU-12, MN-02 | F1, F2, F4 |
| Valve | Handle position | OG-05, MN-02 | F1, F4 |
| Fire extinguisher | Body and pressure indicator | PU-06, RS-03 | All |
| Electrical cabinet | Front panel with indicator lights | PU-05, PU-06, PU-10, MN-02 | F1, F3 |
| Pump or motor | Casing | MF-01, OG-05, PU-12 | F1 |
| Level gauge | Sight glass | PU-12 | F1 |
| Cable joint or junction box | Joint body | PU-07, PU-08 | F2 |
| Door | Door leaf (open or closed) | MF-02, MF-07 | F3 |

Every category has at least five visual variants. Every instance carries a tag plate with its asset ID, used for tag goals. Each scene contains look-alike distractors of the same category to measure wrong-target stops.

**Asset sources.** Use SimReady assets where available: OpenUSD files with physics properties and semantic labels. Check which industrial items the library actually holds. Model missing items as simple parametric assets, for example a gauge as a cylinder with a dial texture. That fidelity is enough for navigation, though not for real gauge reading.

**Open-source environment files.** Only F3 has a ready-made scene. F1 and F2 need to be assembled, and the industrial target objects need to be modelled by hand.

| Source | Fits | Format | Licence | Import effort | Notes |
|---|---|---|---|---|---|
| Isaac Sim 6.2 environment assets: Full Warehouse, Warehouse with Forklifts, Digital Twin Warehouse, Hospital, Office | F3 | USD | Isaac Sim licence (terms not on the page) | Low | Ships with Isaac Sim; no factory or plant scene |
| NVIDIA downloadable asset packs: Industrial (72 assets), Warehouse (763), SimReady Warehouse 01/02, Containers 02 (IBC tanks, drums), USD Explorer factory sample | F1 and F3 clutter | USD | "Free to use within your own projects"; full terms in the Omniverse licence | Low | No gauges, valves, pumps or extinguishers listed |
| DARPA SubT Tech Repo on Gazebo Fuel: 65 worlds, 407 models; tunnel and urban tile sets | F2, F4 | Gazebo SDF + meshes | Not stated | Medium: convert meshes to USD, rebuild colliders | Modular tiles fit the seeded layout generator |
| AWS RoboMaker Small Warehouse | F3 | Gazebo world | Likely MIT-0, not confirmed | Medium | Archived July 2026, unmaintained |

To do by hand: parametric gauges, valves, pumps, cabinets, level gauges, cable joints and fire extinguishers with tag plates, plus the F1 plant-room kit. Sketchfab boiler-room models found so far have no stated licence or are paid.

## Perturbations, episodes and splits

Every approach is tested first in nominal conditions (P0), then under each perturbation at a moderate (P1) and a severe (P2) level. The perturbations reproduce the failure causes in the cases.

| Perturbation | P1 moderate | P2 severe | Evidence | Code |
|---|---|---|---|---|
| Objects moved | 30% of targets moved within their room | Targets moved to another room | Site changes broke setups (OG-05, PU-07) | C5 |
| Blocked path | One obstacle on the shortest path | Two blocks, long detour | Re-planning around blocked route (OG-04) | C4, C5 |
| Added clutter | +20% obstacles | +50% obstacles | Changing construction sites (CI-01, OG-10) | C5 |
| Closed doors | Random doors closed | Doors on the shortest path closed | Staff opened doors before scans (CI-01) | C5 |
| Low light | 30% of nominal light | Dark, robot headlight only | Dark cells, mines, sewers (NU-02, MN-01, CI-04) | C2 |
| Haze or steam | Light haze | Dense fog plus camera noise | Fog inflated map length 42.8% (CI-04); smoke (RS-01) | C2, C4 |
| Moving people and vehicles | 2 walking people | 4 people and 1 forklift | Forklift traffic (MF-04); shared stairs (PU-12) | C6 |
| Floor | Grated or low-friction patches | Wet areas plus steps up to 10 cm | Grated stairs (OG-14); slips (MN-01, CI-04) | C2 |
| Localisation | Odometry drift doubled | 20% LiDAR dropout plus exposure shifts | Drift in repetitive tunnels (PU-08); visual odometry failures (RS-01) | C4 |

### Episode design

- **Start and goal.** Random navigable start. Goals are binned by shortest-path distance: near 3–10 m, mid 10–30 m, far 30–80 m (up to 150 m in tunnels). Path-to-straight-line ratio at least 1.05, as in Habitat's ObjectNav episodes, so straight walks don't dominate.
- **Time budget.** Starting value: 60 s plus three times the shortest-path length at 0.5 m/s. Calibrate it in the pilot.
- **Energy budget.** Twice the energy the frozen locomotion policy uses on the shortest path. In inspection rounds, all five goals share one budget.
- **Fixed episode files.** Start pose, goal, layout seed and perturbation seed are stored in JSON and published with the results.

### Splits

| Split | Layouts | Object variants | Conditions | Used for |
|---|---|---|---|---|
| Train | 25 per family | Training variants | Randomised P0–P2 | Training learned approaches |
| Validation | 5 per family | Training variants | P0, P1 | Tuning and model selection |
| Test, seen layouts | Training layouts, new episodes | Training variants | P0 | Upper bound |
| Test, unseen layouts | 10 held out per family | Held-out variants | P0, then each P1 and P2 | Main results |
| Test, unseen family | Train on F1 and F3, test on F2 | Held-out variants | P0 | Cross-site generalisation |

## Benchmark variables

The benchmark varies 10 factors, measures 20 outcomes, and holds 10 conditions constant. The 11 primary outcomes feed the acceptance criteria. The other 9 explain why an approach passes or fails.

### Independent variables (what you vary)

| ID | Variable | Levels | Why |
|---|---|---|---|
| IV1 | Approach | Modular (map, frontier exploration, open-vocabulary detector); end-to-end RL policy; VLA (NaVILA-style); world-model planner; hybrid. Final candidates come from SQ1 and SQ3 | Main research question |
| IV2 | Scene family | F1–F4 | Site types in the cases |
| IV3 | Layout familiarity | Seen, unseen, unseen family | Site transfer is the main cost (OG-05, PU-07) |
| IV4 | Prior site knowledge | None, floor plan, full map | Taught maps (NU-04), one model per station (PU-04), floor plan in SEEK (RS-03). Measures the setup-effort trade-off |
| IV5 | Goal type | Category, tag, image, language | Success differs by goal type (RS-02) |
| IV6 | Perturbation | P0, then each of the 9 perturbations at P1 and P2 | Failure causes in the cases |
| IV7 | Goal distance | Near, mid, far | Difficulty control |
| IV8 | Task mode | Single goal, round of five | Memory and drift (RS-02, NU-04) |
| IV9 | Sensor configuration | Stock, extended | Hardware cost versus performance |
| IV10 | Latency mode | Paused during inference; real time with the measured latency | Separates what an approach can do from what it can do on board |

### Dependent variables (what you measure)

| ID | Metric | Definition | Unit | Code | Field anchor | Role |
|---|---|---|---|---|---|---|
| DV1 | Inspection success rate | Share of episodes with inspection success | % | C3, C4 | 92% of inspection actions (NU-04) | Primary |
| DV2 | Navigation success rate | STOP within 1.0 m, target in view | % | C4 | 83% in homes (RS-02) | Diagnostic |
| DV3 | SPL | Success × shortest path / max(actual path, shortest path) | 0–1 | C4 | 0.642 (RS-02) | Primary |
| DV4 | Wrong-target stops | STOP at a non-target or wrong-ID instance | % | C3 | False positives (RS-02); right asset data (OG-02) | Primary |
| DV5 | View quality | Target pixel height and view angle at STOP | px, ° | C3, C7 | Unreadable display (MF-08) | Diagnostic |
| DV6 | Time to inspect | Time to a successful STOP; ratio to shortest-path time | s, ratio | C1, C8 | 30 min vs 2 h manual (PU-09) | Diagnostic |
| DV7 | Energy per inspection | Joint mechanical energy per successful inspection | J | C8 | Short patrols between charges (OG-09) | Diagnostic |
| DV8 | Round completion | Goals reached per five-goal round within budget | 0–5 | C8 | Patrol rounds (MF-01) | Primary |
| DV9 | Collision rate | Contacts with static objects | per 100 m | C6 | Collision rate in IndustryNav | Primary |
| DV10 | Human-safety violations | Contacts with people or vehicles; time closer than 0.5 m | count, s | C6 | Forklifts (MF-04) | Primary |
| DV11 | Fall rate | Falls | per 1,000 episodes | C6 | Slip falls (CI-04, MN-01) | Primary |
| DV12 | Interventions by severity | Minor: stuck over 30 s, then recovers. Serious: lost, needs goal reset. Fatal: fall, human contact, crash | per operating hour | C6, C9 | AutoInspect taxonomy (NU-04) | Diagnostic |
| DV13 | Mean time between interventions | Operating hours ÷ (serious + fatal interventions) in long runs | h | C9 | 78 h and 140 h (NU-04) | Primary |
| DV14 | Generalisation gap | Success on seen minus unseen layouts | points | C5 | OG-05, PU-07 | Primary |
| DV15 | Robustness ratio | Success under a perturbation ÷ success at P0 | ratio | C5 | Blocked route (OG-04) | Primary |
| DV16 | Memory gain | Success on goals 4–5 minus goal 1 within a round | points | C3, C5 | About 60% → 90% (RS-02) | Diagnostic |
| DV17 | Inference latency | Time per decision and rate achieved on Orin-class and offboard hardware | ms, Hz | C8 | Optional Jetson Orin on Go2 EDU | Primary |
| DV18 | Compute cost | GPU-hours to train, peak GPU memory, parameters | h, GB, count | C8, C9 | RTX 5090 / A100 budget | Diagnostic |
| DV19 | Site-setup effort | Inputs needed per new site; minutes of site data to reach target success | list, min | C1, C5 | 5 min to under 1 h (MF-01); 2–4 weeks for 500 points (PU-17) | Diagnostic |
| DV20 | Interpretability | Rubric 0–2: shows its map, detections and reason for each STOP | score | C7 | Crews review evidence first (OG-02) | Diagnostic |

### Control variables (what stays fixed)

| Held constant | Value |
|---|---|
| Robot model | Go2 asset, actuator model and mass as shipped |
| Locomotion | One frozen policy checkpoint for all approaches |
| Command interface | (vx, vy, ωz) plus STOP; 0.8 m/s cap |
| Sensors | Same set, resolution and field of view within a configuration |
| Simulation | Isaac Lab and Isaac Sim versions, physics backend, time step |
| Episodes | Same episode files and seeds for every approach |
| Budgets | Same time and energy rules |
| Timing hardware | Same GPU and same Orin-class device for latency |
| Training budget | Same GPU-hour cap per learned approach |
| Pretrained models | Allowed, but declared with their data sources |

## Experimental protocol

Run six experiment blocks instead of a full factorial grid, which would need tens of thousands of cells. Every approach sees the same episode files, so results are paired episode by episode.

| Block | Varies | Fixed at | Episodes per cell | Answers |
|---|---|---|---|---|
| E0 Pilot | Thresholds, budgets, locomotion on PhysX vs Newton | — | 50 | Calibrates success rules and sample sizes |
| E1 Core comparison | Approach × family F1–F3 × seen/unseen | P0, category and tag goals, stock sensors | 250 | Which approach works, and how well it transfers |
| E2 Robustness | Approach × 9 perturbations × P1/P2 | Unseen layouts, category goals | 100 | Which failure causes each approach tolerates |
| E3 Goal type | Approach × category/tag/image/language | Unseen layouts, P0 | 100 | How operators can specify goals |
| E4 Rounds and long runs | Approach in five-goal rounds and continuous runs | Unseen layouts, mixed P0–P1 | 200 rounds; 400 robot-hours | Memory, drift, time between interventions |
| E5 Deployability | Prior knowledge × sensors × latency mode | Unseen layouts, P0 | 100 | Setup effort, hardware cost, onboard feasibility |

An optional E6 runs a small set of episodes on the real Go2 in one indoor site, to compare real and simulated success.

**Sample size.** Episodes needed to estimate a success rate near 80% within ±E:

n = z² p(1 − p) / E² = 1.96² × 0.8 × 0.2 / 0.05² ≈ 246

So 250 episodes per cell give about ±5 points, and 100 episodes about ±8 points.

**Long runs.** 400 robot-hours (for example, 50 parallel robots for 8 simulated hours) should produce about five serious interventions if an approach matches AutoInspect's 78 h (NU-04). With zero events in T hours, report the time between interventions as a lower bound of T / 3 at 95% confidence.

### Statistics

- Train every learned approach with at least 3 seeds and report spread across seeds (Colas et al. 2018).
- Report means with 95% bootstrap confidence intervals; for multi-seed aggregates use the interquartile mean (Agarwal et al. 2021).
- Compare two approaches on paired episodes with McNemar's test; apply Holm correction across comparisons.

**Compute.** RTX 5090 for RL training and most evaluation; A100 for VLA fine-tuning and inference. Camera rendering is the bottleneck, so train at reduced resolution and evaluate at the real camera's resolution. Log GPU-hours per approach as DV18.

## Provisional acceptance thresholds

An approach qualifies for the MVP if it meets every Must criterion on unseen layouts. Thresholds with a field anchor start from that value. The rest are placeholders to settle with MoSCoW and AHP in SQ2.

| ID | Criterion | Metric | Provisional threshold | Anchor | Priority |
|---|---|---|---|---|---|
| M1 | Inspects the right asset | DV1, category and tag goals, P0 | ≥ 80% | 8/10 missions (OG-04); 83% (RS-02); 92% of actions (NU-04) | Must |
| M2 | Rarely stops at the wrong asset | DV4 | ≤ 5% | None; a wrong reading is worse than none | Must |
| M3 | Never touches people or vehicles | DV10 | 0 contacts in all test episodes | Forklift traffic (MF-04) | Must |
| M4 | Rarely falls | DV11 | ≤ 1 per 1,000 episodes | Slip falls (CI-04, MN-01) | Must |
| S1 | Runs long without help | DV13 | ≥ 78 h | AutoInspect test facility (NU-04) | Should |
| S2 | Tolerates moderate site changes | DV15 at P1 | ≥ 0.8 for every perturbation | Blocked route handled (OG-04) | Should |
| S3 | Transfers to new layouts | DV14 | ≤ 10 points | None | Should |
| S4 | Completes inspection rounds | DV8 | ≥ 4 of 5 goals | None | Should |
| S5 | Few collisions | DV9 | Set in pilot against the locomotion baseline | None | Should |
| S6 | Fast enough to deploy | DV17 | Set in pilot from the control-rate need | Optional Jetson Orin (40–100 TOPS) | Should |
| C1 | Understands language goals | DV1, language goals | ≥ 60% | 68.2% in homes (RS-02) | Could |
| C2 | Quick to set up at a new site | DV19 | ≤ 1 h of human input | Under 1 h per complex mission (MF-01) | Could |

The Must set also decides the MVP route in SQ4. If no approach meets M1–M4 everywhere, the MVP is scoped to the scene families and goal types where one does, and the rest moves to the roadmap.

## Traceability matrix

Each need code from the literature review maps to field evidence, to the variables that test it, and to the criteria that judge it. This chain is the scientific basis for SQ2.

| Code | Need | Field evidence | Variables | Criteria |
|---|---|---|---|---|
| C1 Users and workflow | Non-experts set goals and missions quickly | MF-01, MN-02, OG-06 | IV4, IV5; DV6, DV19 | C2 |
| C2 Environment | Works in clutter, low light, haze, wet or grated floors | CI-04, MN-01, NU-02, OG-14 | IV2, IV6; DV1 per perturbation | S2 |
| C3 Targets and goals | Reaches the right asset and captures a usable view | All industry cases; OG-02, MF-08 | IV5; DV1, DV4, DV5, DV16 | M1, M2, C1 |
| C4 Navigation | Efficient paths; recovers from blocked routes and drift | OG-04, PU-08, RS-01 | IV6, IV7; DV2, DV3, DV6 | M1, S2 |
| C5 Generalisation | Keeps working when layouts and objects change | OG-05, PU-04, PU-07 | IV3, IV4, IV6; DV14, DV15 | S2, S3 |
| C6 Safety | No contact with people, no falls, few collisions | MF-04, PU-12, CI-04 | IV6; DV9–DV12 | M3, M4, S5 |
| C7 Reporting | Every stop is explained and evidenced | OG-02, OG-05, CI-05 | DV5, DV20 | Diagnostic only |
| C8 Resources | Fits battery, compute and connectivity | OG-09, CI-06, MN-01 | IV9, IV10; DV7, DV8, DV17, DV18 | S4, S6 |
| C9 Deployment | Reliable over long runs; validated in stages | NU-04, MF-04, PU-07 | IV8; DV13; blocks E0 and E6 | S1 |

## Scope limits, risks and open decisions

Out of scope, stated as limits in the thesis:

- Outdoor substations and offshore decks. The benchmark covers indoor sites only.
- Explosion-proof (Ex) operation. Certification is a document gate in SQ4, not a simulation variable.
- Opening doors or handling objects. The Go2 has no arm, so a closed door is an obstacle.
- Thermal, acoustic and gas sensing. Inspection success means a usable visual view; reading the gauge itself is not scored.

### Risks

| Risk | Effect | Mitigation |
|---|---|---|
| Simple parametric assets look unlike real equipment | Detector and VLA results are biased | Mix in SimReady assets; report results per asset source |
| Camera rendering is slow | Fewer episodes than planned | Size cells in E0; train at reduced resolution |
| Isaac Lab 3.0 breaks 2.x code | Porting cost for published methods such as NaVILA | Budget porting time; pin versions in a container |
| Locomotion policy is weak | Caps every approach | Validate it in E0, including PhysX vs Newton |
| Simulation differs from reality | Results may not transfer | Optional E6 on the real Go2 |

### Open decisions for you

- [ ] Which three to five approaches enter IV1 (from SQ1 and SQ3)
- [ ] Whether to include the multi-level family F4
- [ ] Whether to add a depth camera to the Go2 (sensor configuration "extended")
- [ ] Whether to run the real-robot check E6

## Sources

- Case catalogue: case_studies_inspection.xlsx (55 cases, IDs used throughout)
- Isaac Lab v3.0.0 release
- Isaac Lab environments list (2.1.1)
- NaVILA, Cheng et al.
- Unitree Go2 EDU specifications (RobotShop)
- ObjectNav Revisited, Batra et al. 2020
- IndustryNav, Li et al.
- OmniNavBench, Sun et al. 2026
- NVIDIA SimReady overview
- Colas et al. 2018, How many random seeds?
- Agarwal et al. 2021, Statistical precipice
