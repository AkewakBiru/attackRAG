"""AttackRAG source package."""

import os
import sys

# On macOS, torch and faiss-cpu each bundle their own libomp.dylib.
# Guarding OpenMP before either library loads prevents duplicate-runtime crashes.
if sys.platform == "darwin":
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")
    os.environ.setdefault("OMP_NUM_THREADS", "1")
