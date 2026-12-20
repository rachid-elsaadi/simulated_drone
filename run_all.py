"""Re-create every result of the project in one go (about 20 minutes).

    python run_all.py            Sprint 1 + Sprint 2 + Sprint 3 benchmark + 3D viewer
    python run_all.py --train    also retrain the AI compensator first (+ about 12 minutes)

The trained AI model ships with the repository (drone_sim/models/disturbance_mlp.npz),
so retraining is optional.
"""
import subprocess
import sys
import time

steps = [["run_sprint1.py"], ["run_sprint2.py"], ["evaluate_ai.py"], ["make_viewer.py", "--no-open"]]
if "--train" in sys.argv:
    steps.insert(2, ["train_ai.py"])

t0 = time.time()
for step in steps:
    print(f"\n=== python {' '.join(step)} ===", flush=True)
    subprocess.run([sys.executable, *step], check=True)
print(f"\nAll done in {(time.time() - t0) / 60:.1f} min. Open the viewer with:  python make_viewer.py --open")
