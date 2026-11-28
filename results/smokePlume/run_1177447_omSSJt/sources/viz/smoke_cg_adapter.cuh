// Include the original implementation in this translation unit without changing
// any original file or duplicating the CG algorithm. Only its CLI is renamed.
#pragma once
#define main smoke_unused_original_cg_main
#include "../gpu_cg.cu"
#undef main
