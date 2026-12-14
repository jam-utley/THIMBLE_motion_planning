"""
thimble_vfh_plain_isaac.py -- plain VFH+ (NO moving-obstacle prediction) on scenes A-D in Isaac Sim.
 
    ./python.sh thimble_vfh_plain_isaac.py [--headless] [--scenes A B C D] [--sigma-disp 0.25] [--dropout 0.02]
 
Identical scenes, lighting, video and logging to thimble_vfh_isaac.py (see thimble_isaac_common.py).
"""
from thimble_isaac_common import main
 
if __name__ == "__main__":
    main(planner_kind="vfh", predict=False, label="VFHplain")
 