# Run from the repository root. Reuse the existing Vista compiler/library flags.
# make -f viz/smoke.mk smoke SMOKE_BUILD=/absolute/new/build/directory
include Makefile
SMOKE_BUILD ?= /tmp/rsm-smoke-build
.PHONY: smoke
smoke: $(SMOKE_BUILD)/smoke_sim
$(SMOKE_BUILD)/smoke_sim: viz/smoke_sim.cu viz/smoke_cg_adapter.cuh viz/smoke_core.cuh viz/smoke_render.cuh gpu_cg.cu sparse_prep.hpp gpu_cg_logic.hpp
	mkdir -p "$(SMOKE_BUILD)"
	$(NVCC) $(NVFLAGS) viz/smoke_sim.cu -o "$@" $(GPU_LIBS)
