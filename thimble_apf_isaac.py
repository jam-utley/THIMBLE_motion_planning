"""
thimble_apf_isaac.py -- baseline: plain artificial potential field (apf.py) on scenes A-D in Isaac Sim.
 
    ./python.sh thimble_apf_isaac.py [--headless] [--scenes A B C D] [--sigma-disp 0.25] [--dropout 0.02]
 
Same depth pipeline and rolling grid as VFH+; only the decision rule differs. No escape behaviour.
Identical scenes, lighting, video and logging (see thimble_isaac_common.py).
"""
from thimble_isaac_common import main
 
if __name__ == "__main__":
    main(planner_kind="apf", predict=False, label="APF")
 