# Sample Videos (`samples/`)

Videos (`*.mp4`) are excluded from git (`.gitignore`) to keep the repository lightweight.

## Synthetic Scenarios (`samples/sim/`)
Generate any stress scenario from `sim/scenarios.yaml`:
```bash
python -m sim.belt_sim --scenario stop_start --out samples/sim/
```
Available scenarios: `regular`, `uneven`, `touching`, `ramp`, `stop_start`, `reverse`, `light`, `detector_dropout`.

## Real Clips (`samples/real/`)
Place human-recorded clips and ground-truth files here per `docs/pack/04_RECORDING_PROTOCOL.md`:
- `samples/real/clip1_tune.mp4` (calibration + parameter tuning only)
- `samples/real/clip2_test.mp4` (held-out final evaluation clip)
- `gt_counts.csv`, `gt_belt.csv`, `gt_obj.csv`
