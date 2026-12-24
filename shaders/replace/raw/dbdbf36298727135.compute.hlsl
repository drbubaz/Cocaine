// Adapted from NEAT v0.2.0 (clemthohere/NEAT-Xbox-compatibility-layer), GPL-3.0-or-later.
// Raw lamp shadows (full adaptive rate: 1 tile per workgroup, work list at T1 + 416) for DLSS Ray Reconstruction.
#define LAMP_TILES 1u
#define LAMP_WORK_OFF 416u
#include "lamp_trace.hlsli"
