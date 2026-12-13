// include/strata/kernels/q6_sm60.hpp - STRATA_Q6_SM60=1 (opt-in): the Q6_K output head rewritten IN PLACE (no extra VRAM)
// into the layout of src/kernels/cuda/q6_sm60.cuh and read by a Pascal GEMV whose outputs are bitwise native_q6_k_mmvq's.
// native_mmvq / native_mmvq_il / native_q6_k_mmvq calls on a rewritten matrix take that kernel.  The MTP draft head (a row
// subset gathered from the rewritten head, so in the same layout) registers through native_q6_k_pack, which
// native_q6_k_packed_enabled() makes the MTP drafter call while the switch is on; native_q6_k_unpack forgets either.
#pragma once

namespace strata::kernels {

/// STRATA_Q6_SM60=1, read once (CUDA builds only; always false on HIP).
bool native_q6_k_sm60_enabled();
/// Rewrites a device Q6_K matrix in place and registers it; false (the GGUF layout kept) when the switch is off, the
/// shape is not taken (n_in a multiple of 2048, a 16-byte aligned base) or the load-time self-check
/// (STRATA_Q6_SM60_CHECK=0 skips it) found an output that is not bitwise the GGUF kernels'.  Synchronizes the device.
bool native_q6_k_sm60_repack(void* weights, int n_in, int n_out, const char* what);
/// Tests: puts a matrix rewritten by native_q6_k_sm60_repack back into the GGUF layout and forgets it.
bool native_q6_k_sm60_unrepack(void* weights);

}  // namespace strata::kernels
