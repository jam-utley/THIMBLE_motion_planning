"""
thimble_vfh_isaac.py -- VFH+ WITH moving-obstacle prediction on scenes A-D in Isaac Sim.
 
    ./python.sh thimble_vfh_isaac.py [--headless] [--scenes A B C D] [--sigma-disp 0.25] [--dropout 0.02] [--d-max 64]
 
All scene, lighting, video and logging settings live in thimble_isaac_common.py, so the three
planner scripts run under identical conditions. Not run by the author; see that file's header.
"""
from thimble_isaac_common import main
 
if __name__ == "__main__":
    main(planner_kind="vfh", predict=True, label="VFHpred")
 