#!/usr/bin/env python3
"""Build the benchmark kernel using DAPHNE's existing extension catalog mechanism."""
import json
from pathlib import Path
import subprocess
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
output = Path(sys.argv[1] if len(sys.argv) > 1 else ROOT / "benchmark-results/distinct-map/extension").resolve()
output.mkdir(parents=True, exist_ok=True)
library = output / "libDistinctMap.so"
subprocess.run([
    "c++", "-std=c++20", "-O3", "-fPIC", "-shared", "-DSPDLOG_FMT_EXTERNAL",
    "-I" + str(ROOT / "src"), "-I" + str(ROOT / "build/src"),
    "-isystem", str(ROOT / "thirdparty/installed/include"),
    "-isystem", str(ROOT / "thirdparty/installed/include/eigen3"),
    str(HERE / "Map.cpp"), "-L" + str(ROOT / "lib"), "-lAllKernels",
    "-Wl,-rpath," + str(ROOT / "lib"), "-o", str(library)
], check=True)
catalog = output / "kernels.json"
catalog.write_text(json.dumps([
    dict(opMnemonic="map", kernelFuncName="distinctMap", resTypes=["DenseMatrix<double>"],
         argTypes=["DenseMatrix<double>"], backend="CPP", libPath=str(library)),
    dict(opMnemonic="analyzeData", kernelFuncName="distinctMapAnalyze", resTypes=[],
         argTypes=["DenseMatrix<double>", "bool", "bool", "bool", "bool"], backend="CPP", libPath=str(library))
], indent=2) + "\n")
print(catalog)
