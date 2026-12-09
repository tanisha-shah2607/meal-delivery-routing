"""Every file location used by the project, relative to the repository root (works from any directory)."""
import os

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

DATA = os.path.join(REPO, "data")
MDRPLIB = os.path.join(DATA, "mdrplib")                      # git clone https://github.com/grubhub/mdrplib.git data/mdrplib
INSTANCES = os.path.join(MDRPLIB, "public_instances")
EVALUATOR = os.path.join(MDRPLIB, "MDRP_code", "compute_performance_summary.py")
CHUNKS = os.path.join(DATA, "chunks")                        # built by python -m mdrp.mdrp_chunks

MODELS = os.path.join(REPO, "models")                        # attention checkpoints
RESULTS = os.path.join(REPO, "results")                      # result and summary files
SOLUTIONS = os.path.join(RESULTS, "solutions")               # solution files in the official format (git-ignored)
FIGURES = os.path.join(REPO, "figures")
CONFIGS = os.path.join(REPO, "configs")


def model(name):
    """A checkpoint path: a bare file name means models/<name>; a path with a folder is kept as given."""
    return os.path.join(MODELS, name) if not os.path.dirname(name) else name


def result(name):
    """An output or input file of an experiment: a bare file name goes to results/."""
    return os.path.join(RESULTS, name) if not os.path.dirname(name) else name


def figure(name):
    os.makedirs(FIGURES, exist_ok=True)
    return os.path.join(FIGURES, name)
