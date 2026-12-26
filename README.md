# Robotic gear insertion: contact-force analysis in simulation

A simulated Franka Panda arm picks up three spur gears and slides each one onto its shaft. I used it to find where unrealistic contact forces came from and to remove them.

**Stack:** NVIDIA Isaac Lab 3.0 · Newton physics (MuJoCo-Warp solver) · Python · NumPy · SciPy · Matplotlib · PowerShell

![Gear insertion run](media/insertion.gif)

> All results are from simulation. Nothing here was validated on a real robot.

Status: research code from my lab work (June 2026 – present), shared to show the method and results. It isn't maintained as a library.

## What the test does

For each gear (small, medium, large), the arm:
1. Approaches, closes on the gear's hub and lifts it.
2. Turns it 90° from lying flat to lined up with its shaft.
3. Slides it onto the shaft, using a sideways servo to keep the gear on the shaft's axis.
4. Lets go and backs away.

Every logged step (10 ms) records:
- each contact force on each gear, split by source (left finger, right finger, shaft, back plate, wall, floor, arm);
- how far the fingers sink into the gear, and the gear into the fixture;
- joint torques, split into motor, gravity-compensation, contact and bias terms.

## Results

### Contact model

Soft contacts let the fingers sink 10–23 mm into the gear, which dropped gears or pulled them back off the shaft. With heavy steel gears, finger sink peaked at **9 mm** and settled to about 0.7 mm while holding. With lighter gears, stiffer contacts and a 50 mm/s closing limit, the peak is **under 0.2 mm** in the final settings. Every gear was placed in all 12 single-gear runs and in the full three-gear run.

![Only the stiffest fingers placed all three gears](media/finger_stiffness_outcomes.png)

### Force spikes

I traced the remaining spikes to five causes and fixed each one:

| Cause | Fix |
|---|---|
| Fingers snapping shut at 0.7–0.9 m/s | Close at a limited 50 mm/s |
| Small gear slipping in its grip at seating | Grip force based on the gear's weight |
| ~1 mm aiming error at insertion | Aim from the gear's measured position in the hand |
| Command jump when switching control modes | Start joint moves from the last command; fade out the arm-sag offset over 0.3 s |
| Gear dropping 0.5 mm onto the shaft at release | Lower the gear onto the shaft before opening |

Large gear, original setup vs. final settings:

| Spike | Original | Final |
|---|---|---|
| Grasp shove | 25.9 N | 3.8 N |
| Turn kick | 18.4 N | 3.3 N |
| Seating push | 18.6 N | 2.6 N |
| Release impact | 17.4 N | 0.02 N |
| Force jitter score | 0.85 | 0.20 (−77%) |

In the final three-gear run, every gear ended within 0.15 mm of the plate, with under 0.14° of tilt.

| Before | After |
|---|---|
| ![Forces on the large gear before](media/forces_large_gear_before.png) | ![Forces on the large gear after](media/forces_large_gear_after.png) |

### Checks

- Halving the timestep (2 ms → 1 ms) left placement, holding sink and seating push unchanged.
- Raising contact stiffness 4× (40,000 → 160,000) changed holding sink by only hundredths of a millimetre.
- A press-depth sweep (0–1 mm past the plate) showed seating push scaling with press depth, and every gear still seated at zero press.

More detail: [finger closing speed at grasp](media/grasp_closing_speed.png) · [the last moment of seating](media/seating_large_gear.png)

## Repository layout

| Path | Contents |
|---|---|
| `franka_gear_test.py` | The scripted test, with options `--close-speed`, `--drive-force`, `--seat-from-hand`, `--smooth-handoff`, `--set-down`, `--gear-ke`, `--gear-kd` and more (`--help`) |
| `assets/` | `build_gear_assets.py` (builds the gear and fixture USD files with simple collision shapes), robot kinematics helper, parameters |
| `analysis/` | Summaries, spike/jitter scoring and plotting scripts |
| `scripts/` | PowerShell batch runners (parallel GPU runs) |
| `media/` | Graphs and a clip used in this README |

## Running it

The scripts expect to run from an Isaac Lab 3.0 checkout, with the asset builder in `gear_assets/` and the analysis scripts in `gear_results/`:

```
uv run python gear_assets/build_gear_assets.py --scale 2
uv run python franka_gear_test.py --scale 2 --help
```

The gear CAD meshes and generated USD files are not included in this repository, so you'll need your own gear geometry to rebuild the assets.

## Notes

- The "aim from the gear in the hand" fix uses the simulator's exact gear position. A real robot would need force sensing or vision to do the same.
- I designed the experiments, diagnosed the force sources and chose the fixes.
