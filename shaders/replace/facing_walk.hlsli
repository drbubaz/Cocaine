// The facing walk in two opaque queries.
// Adapted from NEAT v0.2.0 (clemthohere/NEAT-Xbox-compatibility-layer), GPL-3.0-or-later. (NEAT commits 1805346, 9a8858e, 1d3b8cb.)
//
// Eighteen ray tracing programs (the vertex buffer's ray, the gathers, the screen probes) walk a
// structure with every triangle non-opaque: each candidate comes back to the shader, a front face
// keeps the nearest front t (F, the walk's own min) and a back face commits (B, the nearest back
// face, as the query keeps it). Every candidate is a trip out of the ray tracing unit and back.
//
// facing_fast gives the same B, hit and F class from two opaque queries the hardware runs whole:
// - Q1, FORCE_OPAQUE | CULL_FRONT_FACING_TRIANGLES over [0, tmax]: the nearest back face, B*.
//   The walk's committed hit is the nearest back face in [0, tmax]: the same triangle and t.
// - Q2, FORCE_OPAQUE | CULL_BACK_FACING_TRIANGLES over [0, max(next float after B*, band_end)]:
//   the nearest front face, F*. The walk's F is the min of the front faces it was offered, which
//   are every front face below B* (the query's committed t only shrinks to B*) and some of those at
//   or past it, in an order the hardware picks. Below B*: F = min(F0, F*), exactly. At or past B*
//   up to band_end (the consumer's X, the only place F is compared with a value of its own other
//   than B): the walk's F depends on the order, so the lane falls back to the walk.
// The lane falls back to the walk (exact = false) where the two queries cannot answer for it:
// - Q1 committed a front face (an instance with TRIANGLE_CULL_DISABLE: culling is off for it, so Q1
//   saw both sides);
// - Q2 found a front face at or past B* (a tie, or one in the consumer's band).
// Each site keeps its original walk for those lanes, so every lane's result is the walk's.
//
// A build that ran both on every lane and compared them found no difference in hit, B or F class,
// at the highest settings and at the base ones; it is in this file's history.

struct FacingFast {
    bool exact;   // the queries answer for the lane; else run the walk
    bool hit;     // a back face committed
    float t;      // its t (tmax without one)
    uint front;   // the walk's F: min(F0, the nearest front face below B*)
};

// The walks' min: as the translation computes it (signed zeros kept as the console's v_min does).
uint facing_min(uint f, float t) {
    uint o = f | asuint(t);
    return ((o & 0x7FFFFFFFu) == 0u) ? o : asuint(min(asfloat(f), t));
}

// The end of the band where the walk's F depends on the order: the consumer's X when F0 is not
// below it (else F stays F0 or below, whatever the walk meets past B*), clamped to tmax.
float facing_band_end(float x, uint f0, float tmax) {
    return (x <= asfloat(f0)) ? min(x, tmax) : 0.0f;
}

FacingFast facing_fast(RaytracingAccelerationStructure s, float3 o, float3 d, float tmax, uint f0,
                       bool keep_front, float band_end, bool front_on_miss) {
    FacingFast r;
    r.exact = true;
    r.hit = false;
    r.t = tmax;
    r.front = f0;
    if (!isfinite(tmax) || tmax <= 0.0f) {
        r.exact = false;
        return r;
    }
    {
        RayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_CULL_FRONT_FACING_TRIANGLES | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> q;
        RayDesc ray = { o, 0.0f, d, tmax };
        q.TraceRayInline(s, RAY_FLAG_NONE, 0xFFu, ray);
        q.Proceed();
        [branch]
        if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
            float t1 = q.CommittedRayT();
            // Reject front-face hits (TRIANGLE_CULL_DISABLE) and non-normal/non-positive/non-finite
            // or out-of-range t1 (catches -0.0, +0.0, subnormals, negative, NaN, Inf via one range test).
            if (q.CommittedTriangleFrontFace() || (asuint(t1) - 0x00800000u) >= 0x7f000000u || t1 > tmax) {
                r.exact = false;
                return r;
            }
            r.hit = true;
            r.t = t1;
        }
    }
    [branch]
    if (!keep_front || (!r.hit && !front_on_miss)) {
        return r;
    }
    // Up to the next float after B*: a front face at B* itself is found, and falls back (tie).
    // Sanitize band_end against NaN/negative and clamp to tmax so Q2 always gets finite 0 < t2max <= tmax.
    float t2max = r.hit
        ? min(max(asfloat(asuint(r.t) + 1u), (band_end > 0.0f) ? band_end : 0.0f), tmax)
        : tmax;
    {
        RayQuery<RAY_FLAG_FORCE_OPAQUE | RAY_FLAG_CULL_BACK_FACING_TRIANGLES | RAY_FLAG_SKIP_PROCEDURAL_PRIMITIVES> q;
        RayDesc ray = { o, 0.0f, d, t2max };
        q.TraceRayInline(s, RAY_FLAG_NONE, 0xFFu, ray);
        q.Proceed();
        [branch]
        if (q.CommittedStatus() == COMMITTED_TRIANGLE_HIT) {
            float t2 = q.CommittedRayT();
            if (!q.CommittedTriangleFrontFace() || !isfinite(t2) || t2 < 0.0f || t2 > t2max || (r.hit && t2 >= r.t)) {
                r.exact = false;
                return r;
            }
            r.front = facing_min(f0, t2);
        }
    }
    return r;
}

// A lane the queries were not tried for: the walk answers.
FacingFast facing_walk_needed() {
    FacingFast r;
    r.exact = false;
    r.hit = false;
    r.t = 0.0f;
    r.front = 0u;
    return r;
}

// Whether a lane that traces runs the walk: where the queries did not answer for it.
bool facing_walks(bool traced, FacingFast ff) {
    return traced && !ff.exact;
}

// The walk's starting F: the queries' F where they answered (the walk then does not run).
uint facing_front0(FacingFast ff, uint f0) {
    return ff.exact ? ff.front : f0;
}

