"""Explicit opt-in CPU-only cache setup, separate from evaluation."""
import os
import argparse
from backends import nli_path

if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--download",action="store_true")
    args=parser.parse_args()
    os.environ["CUDA_VISIBLE_DEVICES"]="-1"
    print(nli_path(args.download))
