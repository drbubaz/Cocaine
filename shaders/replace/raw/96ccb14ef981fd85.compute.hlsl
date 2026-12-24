// Adapted from NEAT v0.2.0 (clemthohere/NEAT-Xbox-compatibility-layer), GPL-3.0-or-later.
// Raw lamp shadows (eighth rate: 4 tiles per workgroup, work list at T1 + 448) for DLSS Ray Reconstruction.
#define LAMP_TILES 4u
#define LAMP_WORK_OFF 448u
#include "lamp_trace.hlsli"
