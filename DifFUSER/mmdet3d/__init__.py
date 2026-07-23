# Initialize LLVM native targets before CUDA ops are loaded.
# Otherwise Numba JIT (e.g. circle_nms) fails with:
# "Unable to find target for this triple (no targets are registered)".
import llvmlite.binding as llvm

llvm.initialize()
llvm.initialize_native_target()
llvm.initialize_native_asmprinter()
