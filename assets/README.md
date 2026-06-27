# Assets

The figures and clips used in the README.

| File | Shows | Source |
| --- | --- | --- |
| `blind_vs_safe.gif` | Same scene and same 20 candidate grasps, two screeners side by side: the pose-shortcut pick collides, the scene-aware pick reaches a clear grasp. | Isaac Sim |
| `hero_cf_pair.png` | One grasp scored twice; a box added to the corridor flips the planner feasible to infeasible while the model's score does not move. | render |
| `grn_panda.gif` | GRN's panda_3d_4 scene: a 40 degree tilted pole reads as an upright clear box, GRN scores the grasp feasible (p = 0.85), and the arm follows it into the lean. | PyBullet |
| `pr2_kitchen.gif` | PIGINet's PR2 kitchen: the right arm reaches a counter pick that a box blocks; PIGINet scores it p = 0.90 (clear was 0.87). | PyBullet |

The `grn_panda` and `pr2_kitchen` clips carry the models' actual released-weights scores; the GRN tilt false-clear and the PIGINet kitchen numbers are detailed in `docs/models.md`.
