# FSM Quantitative Comparison

Use the same fault, severity, and random seeds for `b0_fixed_fsm` and `ours`.
The resulting figure reports final task success with Wilson 95% confidence intervals,
plus the paired outcome distribution for each seed. Do not compare raw completion time
across failed and successful episodes because fixed-FSM failures stop earlier.

Run a paired pilot experiment:

```bash
MUJOCO_GL=egl PYTHONPATH=scripts python3 scripts/run_dual_arm_experiments.py \
  --faults transport_slip vision_occlusion synchronization_delay dynamic_obstacle \
  --policies b0_fixed_fsm ours \
  --seeds 1000 1001 1002 1003 1004 1005 1006 1007 1008 1009 \
  --severities 1.0 \
  --output results/fsm_vs_ours
```

For the project evaluation, use 30 or more held-out paired seeds and a frozen recovery
experience graph. Then install the optional plotting dependency and generate the figure:

```bash
python3 -m pip install -r requirements-plot.txt
PYTHONPATH=scripts python3 scripts/plot_fsm_comparison.py \
  --input results/fsm_vs_ours/episodes.csv \
  --output results/fsm_vs_ours/fsm_vs_ours.png
```

The command also writes `fsm_vs_ours_summary.csv` and a PDF copy of the figure.
