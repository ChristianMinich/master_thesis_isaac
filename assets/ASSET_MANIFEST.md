# Asset Manifest — Go2 indoor terrain-course materials & obstacle props

Research/download pass for the `terrain_course` task (`rl/isaac_lab/terrain_course_env_cfg.py`,
see `rl/isaac_lab/TERRAIN_COURSE.md` for the course layout). Two passes are recorded here:
(1) **visual/friction surface materials** for the course's flat segments, and (2) a follow-up
research pass into **real, physically-collidable obstacle props** (pallets, crates, boxes)
usable as scatter obstacles / domain-randomization variety, distinct from the course's own
sequential procedural geometry. All collision-critical *course* geometry (ramps, steps,
thresholds, beams, uneven/rough terrain, platforms, walls) stays procedural primitive
geometry already authored in `rl/isaac_lab/terrain_scene_cfg.py` — see "Procedural Geometry
Recommended" below for why no mesh assets were downloaded for those specifically.

Two curated sources were used, in priority order:

1. **NVIDIA-Omniverse/PhysicalAI-SimReady-Materials** (GitHub, official NVIDIA repo, MIT-0
   license) — native USD/MaterialX materials distilled from NVIDIA's own vMaterials 2
   library. Preferred first per the research priority order (NVIDIA/Omniverse source,
   USD-native, NVIDIA GitHub repo all at once). Its release archives are large per-category
   ZIPs (200 MB–1.7 GB, hundreds of material variants each), so rather than downloading a
   whole category only the exact `.usda` + referenced texture files for one selected
   material per surface were extracted via a byte-range HTTP reader (`zipfile` over HTTP
   `Range` requests) — no full-archive download was needed or performed.
2. **ambientCG** (ambientcg.com, CC0 1.0 / public domain) — used only for the two surfaces
   the NVIDIA collection doesn't currently publish (Wood, Rubber have no category in that
   repo's v0.2.0 release). Downloaded as ambientCG's own "1K-JPG" package, which already
   includes a native USD (`.usdc`) file, not just loose textures.

NVIDIA's local Isaac Sim install (`/home/deepspace/Dokumente/dettler/isaacsim`) does **not**
carry a usable copy of vMaterials 2 itself — only a single test-fixture MDL file exists in
an extension's test-stage cache, not a real browsable library — so it was not a viable
source without a live Nucleus connection. The GitHub PhysicalAI-SimReady-Materials
distillation was the practical open, offline-downloadable substitute.

## Downloaded assets

| Asset | Category | Source | Original URL | Local Path | Format | License | Isaac Sim Notes |
|---|---|---|---|---|---|---|---|
| Carpet_Woven | Carpet | NVIDIA PhysicalAI-SimReady-Materials v0.2.0 | `github.com/NVIDIA-Omniverse/PhysicalAI-SimReady-Materials/releases/download/v0.2.0/Carpet.zip` (material extracted, not the full 365 MB archive) | `assets/materials/nvidia_simready/Materials/Carpet/Carpet_Woven.usda` (+ `textures/`, + shared `../../open_pbr_uber_base_class.usda`) | USD (.usda) + MaterialX/OpenPBR shader graph, 4× 4096×4096 JPG maps (diffuse/normal/glossy_roughness/glossy_weight) | MIT-0 (NVIDIA Corp.) | Native USD `Material` prim, ready to bind directly via `UsdShade` — no conversion needed. Visual/friction material only, no mesh/collision (bind onto the existing procedural carpet pad). Requires `open_pbr_uber_base_class.usda` one directory above `Materials/` — **do not move the `.usda` without its sibling `textures/` folder and the shared base-class file two levels up**, the reference is a relative `subLayers` path. |
| Ceramic_Tiles_Square_White | Tile | NVIDIA PhysicalAI-SimReady-Materials v0.2.0 | `.../releases/download/v0.2.0/Ceramic.zip` (material extracted, not the full 1.2 GB archive) | `assets/materials/nvidia_simready/Materials/Ceramic/Ceramic_Tiles_Square_White.usda` (+ `textures/`) | USD (.usda) + MaterialX/OpenPBR, 3× 4096×4096 JPG maps | MIT-0 (NVIDIA Corp.) | Same native-USD binding as above. Plain square ceramic tile pattern — matches an indoor tiled-floor segment. Same shared base-class dependency. |
| Diamond_Plate_Single_Tear | Metal flooring/plates | NVIDIA PhysicalAI-SimReady-Materials v0.2.0 | `.../releases/download/v0.2.0/Metal.zip` (material extracted, not the full 1.0 GB archive) | `assets/materials/nvidia_simready/Materials/Metal/Diamond_Plate_Single_Tear.usda` (+ `textures/`) | USD (.usda) + MaterialX/OpenPBR, 1× 2048×2048 normal-map JPG (diamond-plate relief is normal-mapped, base color/roughness are procedural in the shader graph) | MIT-0 (NVIDIA Corp.) | Same native-USD binding. This is an actual industrial diamond-plate (checker-plate) walkway pattern — a direct match for "metal flooring/plates", not just a generic metal swatch. Same shared base-class dependency. |
| Concrete_Precast_Light_Gray | Concrete | NVIDIA PhysicalAI-SimReady-Materials v0.2.0 | `.../releases/download/v0.2.0/Concrete.zip` (material extracted, not the full 1.1 GB archive) | `assets/materials/nvidia_simready/Materials/Concrete/Concrete_Precast_Light_Gray.usda` (+ `textures/`) | USD (.usda) + MaterialX/OpenPBR, 3× 4096×4096 JPG maps | MIT-0 (NVIDIA Corp.) | Same native-USD binding. Clean, light precast concrete — plain warehouse/factory floor look for the course's flat concrete segment. Same shared base-class dependency. |
| Concrete_Rough | Rough/irregular surface (visual only) | NVIDIA PhysicalAI-SimReady-Materials v0.2.0 | `.../releases/download/v0.2.0/Concrete.zip` (material extracted, same archive as above, no extra download) | `assets/materials/nvidia_simready/Materials/Concrete/Concrete_Rough.usda` (+ `textures/`) | USD (.usda) + MaterialX/OpenPBR, 4× 4096×4096 JPG maps | MIT-0 (NVIDIA Corp.) | Same native-USD binding. **Visual material only** — the actual roughness/unevenness of the course's "rough ground" and "uneven bed" segments comes from procedural box-grid collision geometry (`terrain_scene_cfg.py`), not this texture; this is available if/when that segment gets a matching worn-concrete look instead of a flat display color. Same shared base-class dependency. |
| WoodFloor051 | Wood flooring | ambientCG | `ambientcg.com/a/WoodFloor051`, downloaded via `ambientcg.com/get?file=WoodFloor051_1K-JPG.zip` | `assets/materials/ambientcg/wood_floor/` (`.usdc` + `.mtlx` + Color/Roughness/Displacement/AmbientOcclusion/NormalGL JPGs, 1024×1024, + preview PNG) | Native USD (.usdc, binary crate) + MaterialX (.mtlx) + JPG maps | CC0 1.0 / Public Domain | Ships as an already-built native USD material (verified `PXR-USDC` file header) — no MDL/import step, reference directly. Plain wood-plank flooring, appropriate scale/tiling for a floor segment. |
| Rubber004 ("Black Floor Gym Rubber") | Rubber flooring / rubber mats (also stands in for "thick mats", see note) | ambientCG | `ambientcg.com/a/Rubber004`, downloaded via `ambientcg.com/get?file=Rubber004_1K-JPG.zip` | `assets/materials/ambientcg/rubber_mat/` (`.usdc` + `.mtlx` + Color/Roughness/Displacement/NormalGL JPGs, 1024×1024, + preview PNG) | Native USD (.usdc) + MaterialX (.mtlx) + JPG maps | CC0 1.0 / Public Domain | Same native-USD binding, no conversion needed. ambientCG's own tag for this asset is literally "Black Floor Gym Rubber" — a thick rubber gym/exercise mat is the same real-world material family as a rubber floor mat, so this one texture covers both "rubber flooring/mats" and "thick mats" from the task list rather than downloading a near-duplicate asset that would add no real additional value. |
| Go2 articulation *(pre-existing, not downloaded this pass)* | Robot | Isaac Lab Nucleus (`isaaclab_assets` `UNITREE_GO2_CFG`) | Nucleus: `Robots/Unitree/Go2/go2.usd` | `assets/robots/go2.usd` | USD | NVIDIA Isaac Lab asset license (research/eval use) | Listed for completeness only — already present in the project, used unchanged by all three RL tasks (`door_nav`/`obstacle_course`/`terrain_course`). |

All seven downloaded materials are **surface/visual materials, not geometry** — they carry
no inherent physical footprint; they get UV-tiled onto whatever procedural floor-pad
dimensions `terrain_geometry.py`/`terrain_scene_cfg.py` already define (each pad spans the
full ~4.0 m corridor width × ~1.2 m segment length, see `TERRAIN_COURSE.md`'s course-layout
table). None of them contain or need collision geometry.

Every downloaded `.usda`/`.usdc` file was verified after download: JPEG/PNG maps opened and
`.verify()`-checked cleanly with Pillow (zero failures across all 15 texture files), both
`.usdc` files were confirmed to carry the real `PXR-USDC` binary-crate header (not an HTML
error page saved with a `.usdc` extension), and both source ZIP archives passed
`zipfile.testzip()` with no CRC errors. Removed as unnecessary before finalizing: ambientCG's
`.blend` (Blender) and `.tres` (Godot) project files (not usable in Isaac Sim) and the
DirectX-convention `NormalDX` maps (both assets' own `.mtlx`/`.usdc` reference the
OpenGL-convention `NormalGL` map only — `NormalDX` was an unused duplicate).

## Obstacle props (follow-up research pass)

Separate from the course's own sequential procedural geometry, researched what *real*,
already-collidable obstacle objects exist for scatter/domain-randomization variety (the kind
of thing `door_nav`'s `GarageScene`/`obstacle_course`'s corridor already scatter in as props —
pallets, cones, a dolly, a cabinet). Source: **`nvidia/PhysicalAI-SimReady-Warehouse-01`**
(Hugging Face dataset, CC-BY-4.0, 753 OpenUSD props/assemblies/scenarios). Unlike the
`GarageScene`/`RoomScene` props already in this project (visual-only USDs needing a
post-spawn `CollisionAPI` fixup event, per `props.py`'s existing pattern), **every asset in
this dataset already ships `PhysicsCollisionAPI` pre-applied** (convex-hull or triangle-mesh
approximation, confirmed by string-scanning the downloaded files) — no fixup needed if these
are ever wired into a scene. Rigid-body components are deliberately *not* pre-applied (per
the dataset's own README) so whoever uses an asset chooses static vs. dynamic.

The dataset's own catalog CSV (`physical_ai_simready_warehouse_01.csv`, 753 rows) was
downloaded and searched by keyword to survey the whole thing rather than browsing folders
one at a time; only two assets were pulled per file after checking each one's actual
per-file size on the Hugging Face API (this repo supports plain per-file HTTPS downloads
under `resolve/main/<path>`, no need to pull the ~15 GB full archive).

| Asset | Category | Source | Original URL | Local Path | Format | License | Isaac Sim Notes |
|---|---|---|---|---|---|---|---|
| Pallet_A1 | Obstacle prop — real step/platform-scale object | NVIDIA PhysicalAI-SimReady-Warehouse-01 (HF dataset) | `huggingface.co/datasets/nvidia/PhysicalAI-SimReady-Warehouse-01/resolve/main/Props/general/Pallet_A1/...` | `assets/obstacles/nvidia_simready_warehouse/Pallet_A1/` (`Pallet_A1.usd` mesh + `Pallet_A1_physics.usd` collision layer + `materials/textures/*.png`, 2048×2048 Albedo/Normal/ORM) | USD (native, both files confirmed `PXR-USDC`) | **CC-BY-4.0 — attribution required**: "NVIDIA PhysicalAI-SimReady-Warehouse-01, NVIDIA Corporation, CC-BY-4.0, https://huggingface.co/datasets/nvidia/PhysicalAI-SimReady-Warehouse-01" | Collision already included (`PhysicsCollisionAPI` + convex-hull approximation on the `_physics.usd` sublayer — must keep it alongside the base `.usd`, it references `./Pallet_A1.usd` by relative path). Standard pallet, ~1.2 m × 0.8 m × 0.14 m real-world scale — usable as a real scatter obstacle a Go2 must step onto/over, distinct from (and a real-object complement to) the procedural low-step/platform segments. |
| Cardbox_B2 | Obstacle prop — small step-over/scatter object | NVIDIA PhysicalAI-SimReady-Warehouse-01 (HF dataset) | `.../Props/general/Cardbox_B2/...` | `assets/obstacles/nvidia_simready_warehouse/Cardbox_B2/` (`Cardbox_B2.usd` + `Cardbox_B2_physics.usd` + `materials/textures/*.png`, 2048×2048) | USD (native, both `PXR-USDC`) | Same CC-BY-4.0 attribution as above | Same already-included collision pattern. A plain cardboard box (catalog mass 1.0 kg) — light, low, useful as a small step-over/knock-into obstacle for visual and physical variety in scatter placement, cheap to randomize in number/position. |

Both were validated the same way as the material downloads: every `.usd`/`_physics.usd`
confirmed to open with the real `PXR-USDC` binary-crate header, every `.png` texture opened
and `.verify()`-checked cleanly with Pillow (6/6 pass), and each prop's base mesh file was
string-scanned to confirm it references its own co-located `materials/textures/*.png` files
(not an external or missing path) and NVIDIA's standard `OmniPBR.mdl` shader.

**Considered and explicitly not downloaded**, to keep this pass curated rather than
grabbing everything that matched a keyword:

- **RampLong_A1** — the *only* ramp-labeled asset in the entire 753-item catalog (mislabeled
  "Guard Rail" in the dataset's own classification column, 50 kg mass). Almost certainly a
  loading-dock/pallet-jack ramp, not a Go2-scale incline, and — critically — offers no
  control over rise/run/angle the way `terrain_geometry.py`'s computed
  `atan2(rise, run)` procedural ramp already does. Not worth the download for a strictly
  worse fit on the one dimension (slope/height) that actually matters for this course.
- **SM_PlasticWallBarrier_A03_Orange_01** — real object, but its base mesh alone is ~19 MB
  (vs. Pallet/Cardbox's 60–90 KB), disproportionate for what is, for training purposes, a
  flat vertical obstacle no different in function from the procedural wall `CuboidCfg`s
  already used everywhere else in this project (`door_nav`, `obstacle_course`, and this
  course's own goal wall). Skipped as exactly the kind of "large asset for a purely cosmetic
  gain" the task's own selection criteria warn against.
- **Crate variants** (35 in the catalog, various colors/sizes) — skipped as a near-duplicate
  of Cardbox_B2's role (a small step-over/scatter box); adding one wouldn't provide
  meaningfully different training signal, matching the task's own "avoid duplicate assets
  that add no additional value" guidance.
- **Racks/shelving, guard rails/fences, ladders, carts/dollies, pipes** — all present in the
  catalog (43/15/9/9/6 hits respectively) but are either far larger than an indoor corridor
  obstacle needs, or (ladders, carts) not something a legged robot would ever be expected to
  traverse over/through — out of scope for a ground-locomotion obstacle course.

## Procedural Geometry Recommended (not downloaded — intentionally)

All of the following were evaluated and deliberately **not** sourced as external assets.
This matches the decision already made and documented in `rl/isaac_lab/TERRAIN_COURSE.md`
when the course itself was built — reconfirmed here rather than overridden:

| Object | Why procedural, not downloaded |
|---|---|
| Ramp (up/down) | A tilted `CuboidCfg` box gives exact, correct collision from the moment it spawns, with dimensions/angle computed exactly from `atan2(rise, run)` in `terrain_geometry.py`. An imported ramp mesh would need collision authored or approximated (convex hull/SDF) and would reintroduce exactly the "does the collision match the visual" reliability problem primitive geometry avoids — for a purely cosmetic gain, since friction/appearance is already covered by the material downloads above. |
| Low step / raised platform | Same reasoning — a flat-top `CuboidCfg` at the right height is trivially exact collision; no mesh has an advantage here. |
| Raised threshold | A thin box strip; same reasoning, and at 4 cm tall a downloaded "threshold" asset would be overkill for what's essentially a rectangular ridge. |
| Low beam (step-over) | Same — a horizontal bar `CuboidCfg`; the whole point is a precise step-over height, which is easiest to guarantee with a primitive. |
| Uneven bed (±2 cm) / rough ground bed (±5 cm) | Built as a per-cell grid of `CuboidCfg` boxes with randomized height jitter (`terrain_scene_cfg.py`) — this is exactly what a "rough terrain" downloadable asset would try to approximate anyway, except procedural generation gives exact control over amplitude (already exposed as `TERRAIN_UNEVEN_AMPLITUDE`/`TERRAIN_ROUGH_AMPLITUDE` env-var curriculum knobs) and guarantees no interpenetration/gaps. A displacement-mapped or sculpted mesh would need real collision authored separately (PhysX cannot cook fine high-frequency mesh detail reliably at scale, per this project's own prior experience with a 50M-vertex scanned mesh — see `isaac_lab_rl_pipeline.md` project memory) for no real benefit over a box grid. |
| Walls / goal wall | Plain flat `CuboidCfg` slabs, consistent with how `door_nav`'s and `obstacle_course`'s rooms are already built in this project. An imported wall asset would add nothing (no aesthetic requirement was given, and friction/visual distinction isn't needed on walls the robot doesn't walk on). |

No external indoor "environment" assets (freestanding furniture, shelves, boxes, partitions)
were downloaded either: the terrain-course requirement is a strictly one-directional forced
corridor with no alternate path, which the existing procedural wall/pad layout already
enforces on its own — adding loose furniture would only risk an accidental bypass route or
an unintended collision-cleanup task (referenced/imported prop USDs in this project ship
visual-only and need a post-spawn `CollisionAPI` fixup event, per `props.py`'s existing
pattern) for zero benefit to this specific course.

## Not pursued

- **NVIDIA vMaterials 2** (the bundled Omniverse/Isaac Sim MDL library) — the locally
  installed Isaac Sim only ships a single unrelated test-fixture MDL file, not a real,
  browsable copy of the library; the full library is served from NVIDIA's Nucleus asset
  server and isn't a static downloadable file set. PhysicalAI-SimReady-Materials (used
  above) is NVIDIA's own open, statically-downloadable distillation of the same library, so
  it was used instead rather than requiring a live Nucleus connection.
- A dedicated "interlocking foam gym mat" texture was searched for on ambientCG specifically
  (to keep "thick mats" visually distinct from "rubber mat") — no such asset exists there;
  `Rubber004` already covers this (see its table row above) so nothing further was
  downloaded rather than accepting a lower-quality or off-topic substitute.
