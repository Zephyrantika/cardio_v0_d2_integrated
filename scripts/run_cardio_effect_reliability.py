"""Run finite effect reliability and conditional author-scale diagnostics."""
from pathlib import Path
import argparse
import os
import sys

ROOT=Path(__file__).resolve().parents[1]
os.environ["OMP_NUM_THREADS"]="1"
os.environ["OPENBLAS_NUM_THREADS"]="1"
if os.name == "nt":
    os.environ["PATH"]=str(Path(sys.executable).parent/"Library/bin")+os.pathsep+os.environ.get("PATH","")
sys.path.insert(0,str(ROOT/"src"))
from cardio_mechanism_system.effect_reliability_trial import run_trial
from cardio_mechanism_system.io import configure_logger


def main() -> None:
    """Accept a project location independently of the invoking directory."""
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root",type=Path,default=ROOT)
    args=parser.parse_args();configure_logger();run_trial(args.root)


if __name__=="__main__":main()
