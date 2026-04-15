# LiDAR to Sionna Scene Builder

Builds a [Sionna RT](https://nvlabs.github.io/sionna/rt/) ray-tracing scene for the [AERPAW](https://aerpaw.org/) LW testbed at NC State by combining airborne LiDAR, satellite imagery, and a small library of 3-D assets (lattice towers, fences, enclosures, huts, farm buildings, trees).

The output is a `lw_1_aerpaw.xml` scene plus per-object PLYs, ready to be loaded directly into Sionna RT for propagation simulations.

![Blender preview of the assembled scene](blender_preview.png)

## What the pipeline does

1. **Crop** a square region around a lat/lon from a full-county LiDAR tile and tile a matching satellite texture (`prep_scene.py`).
2. **Analyze** the crop: build a 2 m DEM from ground returns, build a CHM (canopy height model) from the tree-point DSM/DTM, run LangSAM on the satellite image to detect building footprints, and detect / deduplicate tree locations (`build_sionna_scene.py`).
3. **Place** AERPAW LW towers, fences, enclosures, huts, farm buildings, and trees into the scene and tunable detection thresholds in `sionna_scene_objects.py`.
4. **Compile** reusable objects in `objects/src/*.py` into portable mesh assets under `objects/out/*.json`.
5. **Assemble** the final 3-D scene in Blender (`sionna_blender.py`): build the terrain mesh, instantiate the object assets at the placements from `scene_layout.json`, write one binary PLY per instance, and generate the Mitsuba XML.

```
  Whole project/NC-State.las ──► prep_scene.py ──► scene.las + texture.png
                                                          │
                                                          ▼
                                      build_sionna_scene.py
                                      ├─ DEM (LiDAR ground)
                                      ├─ CHM (DSM − DTM)
                                      ├─ LangSAM building detection
                                      ├─ tower / fence / enclosure placement
                                      ├─ tree placement + dedup
                                      └─ objects/out/*.json
                                                          │
                                                          ▼
                                          export/scene_layout.json
                                          + export/terrain_texture.png
                                                          │
                                                          ▼
                               blender --background --python sionna_blender.py
                                                          │
                                                          ▼
                          sionna_scene/lw_1_aerpaw.xml  +  meshes/*.ply
```

## Current limitation: LiDAR inputs are required

The pipeline is **not yet usable without LiDAR data**. At the moment you must supply the LiDAR tile plus the tree-point LiDAR/DSM before anything can run. There is no public-DEM import, no OSM-building fallback, and no "tower-only" quick path.

If you want to reuse this codebase for a different site without a LiDAR scan, the items in [Roadmap / TODO](#roadmap--todo) need to be done first.

### Required inputs/files 

| Path | Description |
| --- | --- |
| `NC-State.las` | Full NC State LiDAR point cloud (EPSG:2264 ft) |
| `trees/NC_State_Trees.las` | Tree LiDAR (used for DTM under canopy, EPSG:32617) |
| `trees/NC_State_Trees_dsm.tif` | Pre-computed DSM raster from the tree LiDAR |


## Roadmap / TODO

Contributions welcome. The following items are what's needed to make this project usable outside the AERPAW / NC State context:

- [ ] **Optional LiDAR input.** Allow `build_sionna_scene.py` to run with no LiDAR file by falling back to a public DEM (e.g. SRTM 30 m, Copernicus GLO-30, or USGS 3DEP) for terrain.
- [ ] **Optional tree LiDAR.** Derive a coarse CHM from a public canopy product so tree placement works without a local tree-point LiDAR.
- [ ] **Public satellite imagery path.** `prep_scene.py` currently uses a Mapbox token; add an opt-in fallback to a freely usable tile source (or document how to plug one in).
- [ ] **Building detection without LangSAM weights.** Add an alternative footprint source (e.g. OSM building geometries, Microsoft Global Building Footprints) for users who cannot / do not want to download the ~3 GB GroundingDINO + SAM weights.
- [ ] **Config file instead of in-code constants.** Move thresholds in `sionna_scene_objects.py` (`DETECTION_CONFIG`, tower/tree geometry) into a user-editable config.
- [ ] **Example scene + smoke test.** Example.

## Main files

| File | What it does |
| --- | --- |
| `prep_scene.py` | Crops a 1.2 km × 1.2 km square from the full LiDAR and tiles a Mapbox satellite texture aligned to the crop. |
| `build_sionna_scene.py` | DEM / CHM / detection / placement / export. Writes `scene_layout.json` + `scene_data.json`. |
| `sionna_scene_objects.py` | Shared config: materials, geometry defaults, placement, and render / export settings. |
| `objects/src/*.py` | Source builders for reusable scene assets (towers, fences, huts, farm buildings, tree variants). |
| `objects/out/*.json` | Compiled object files consumed by `sionna_blender.py`. |
| `sionna_blender.py` | Copied into `export/`. Builds terrain, instantiates object assets, writes binary PLYs, and generates the Mitsuba XML. |

## Usage

### 1. Prepare the scene crop

```bash
python3 prep_scene.py --center-latlon 35.72750947 -78.69595819 --crop-size-m 1200 1200
```

Produces `scene.las` and `texture.png` in the working directory.

### 2. Build the Sionna scene data

```bash
python3 build_sionna_scene.py
```

This step:

1. Reads `scene.las` and centers it on its centroid (LW1 falls near the origin in local metres).
2. Builds a 2 m DEM from class-2 ground returns (PMF fallback if classification is unreliable).
3. Builds a CHM from `trees/NC_State_Trees_dsm.tif` minus a DTM derived from the tree LAS (cached as `.dtm_cache_*.npy` on first run).
4. Runs LangSAM (`"building . house . barn . shed . roof"`) on the satellite texture to detect building footprints; false positives (fields, flat pixels, tree crowns) are filtered using the CHM.
5. Places every tower from `TOWER_REGISTRY` that falls inside the scene bounds. LW1 is the primary. Each tower gets a 6 m × 6 m fence; non-LW1 towers get a 1 m × 1 m × 1.5 m equipment enclosure.
6. Places trees wherever the CHM ≥ 3 m, one tree per ~6 m grid cell, capped at 15 m height, then de-duplicates overlapping crowns (keeps the tallest).
7. Compiles `objects/src/*.py` into `objects/out/*.json` mesh assets.
8. Writes `export/scene_layout.json`, `export/scene_data.json`, `export/terrain_texture.png`, and `texture_w_objects.png` (debug overlay).

### 3. Build the 3-D scene in Blender

```bash
cd export
blender --background --python sionna_blender.py
```

Inside Blender the script:

- Reconstructs the terrain mesh and applies the satellite texture.
- Loads mesh assets from `export/object_assets/` and instantiates them at the transforms stored in `scene_layout.json`.
- Writes every instance as a binary PLY directly. Trees are also aggregated into two merged meshes inside Blender for viewport visualization.
- Generates `sionna_scene/lw_1_aerpaw.xml` (Sionna RT ready).

## Configuration

High-level tuning lives in `sionna_scene_objects.py`:

- `TOWER_REGISTRY`: add / edit towers (lat, lon, height).
- `PRIMARY_TOWER_NAME`: which registry entry centers the scene.
- `DETECTION_CONFIG`: building / tree detection thresholds and filters.
- `TOWER_OBJECT`, `FENCE_OBJECT`, `ENCLOSURE_OBJECT`: reusable object geometry defaults.
- `HUT_OBJECT`, `FARM_BUILDING_OBJECT`, `TREE_OBJECT`: authored asset sizes and placement / scaling behavior.

## Dependencies

```bash
pip install laspy numpy scipy Pillow pyproj rasterio segment-geospatial
```

Blender is invoked as a subprocess for the final step; only a headless Blender install is needed for the export path.

LangSAM (inside `segment-geospatial`) pulls GroundingDINO + SAM weights (~3 GB) on first run.

## Outputs

After a full run:

```
export/
├── scene_data.json           # legacy scene payload
├── scene_layout.json         # versioned terrain + asset instance layout
├── terrain_texture.png       # enhanced satellite texture
├── texture_w_objects.png     # overlay: red buildings, green trees, tower crosses
├── sionna_blender.py         # Blender driver
├── sionna_scene_objects.py   # shared material / specs
├── object_assets/*.json      # compiled mesh assets
└── sionna_scene/             # produced by the Blender step
    ├── lw_1_aerpaw.xml
    ├── meshes/*.ply
    └── textures/terrain_texture.png
```

## License / attribution

The LiDAR and satellite inputs used to develop this pipeline are not redistributed here. Unfortunately, I can't share the data for now unless you have a project with AERPAW; satellite imagery was pulled via Mapbox. 
