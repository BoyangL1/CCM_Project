"""Run the user's authorized exploratory SR memory-decay experiment."""
from pathlib import Path
import sys
ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT))
from threadpoolctl import threadpool_limits
from phase_05_memory_decay.src.experiment import check_gate, main
if __name__ == '__main__':
    with threadpool_limits(limits=1):
        main()
