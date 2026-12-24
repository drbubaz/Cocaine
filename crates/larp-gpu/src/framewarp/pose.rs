// Adapted from larp-more-better v0.6.3 (GPL-3.0-or-later).
//! Late input and right-handed reprojection for Tequila's real-frame presenter.
//! The DLSS-G path consumes the same target in its analytic distortion field.
use super::{ConsumedInput, View, axis, dot3};

pub(super) type Matrices = [[[f32; 4]; 4]; 3];

fn fresh(anchor: u64, stamp: u64) -> bool {
    anchor != 0 && anchor <= stamp && stamp - anchor <= 100_000_000
}

// #109: the earlier anchor can legitimately be over 100 ms old at present.
// It only had to be valid when its camera was sampled.
pub(super) fn anchors_valid(a: ConsumedInput, b: ConsumedInput, live: u64, now: u64) -> bool {
    a.compatible(b)
        && fresh(a.mouse_ts, a.frame_ns)
        && fresh(b.mouse_ts, b.frame_ns)
        && b.frame_ns <= now
        && now - b.frame_ns <= 100_000_000
        && a.mouse_ts <= b.mouse_ts
        && fresh(live, now)
}

/// Estimate phase between raw packets from the last eight intervals. Use
/// the same delayed cutoff as the camera predictor. Never cross a pause.
pub(super) fn phase(
    history: &std::collections::VecDeque<super::MouseSample>,
    cutoff: u64,
) -> [f64; 2] {
    let mut samples = history.iter().rev().skip_while(|s| s.ts_ns > cutoff);
    let Some(last) = samples.next() else {
        return [0.0; 2];
    };
    let lag = cutoff - last.ts_ns;
    if lag >= 6_000_000 {
        return [0.0; 2];
    }
    let Some(first) = samples.nth(7) else {
        return [0.0; 2];
    };
    let span = last.ts_ns.saturating_sub(first.ts_ns);
    if !(1..=100_000_000).contains(&span) {
        return [0.0; 2];
    }
    [last.x - first.x, last.y - first.y]
        .map(|counts| (counts as f64 * lag as f64 / span as f64).clamp(-0.5, 0.5))
}

/// Keep the even-time rate estimate between counts. When the residual
/// follows the last packets, taper their fractional phase from two to four
/// counts without the old three-count discontinuity (#109).
pub(super) fn mouse_lead(counts: f64, gain: f64, even: f64, rate_lead: f64, phase: f64) -> f64 {
    let exact = counts * gain * even;
    let taper = ((4.0 - counts.abs()) * 0.5).clamp(0.0, 1.0);
    if counts * phase > 0.0 {
        return (counts + phase * taper) * gain * even;
    }
    if exact * rate_lead < 0.0 {
        return exact;
    }
    exact * (1.0 - taper) + rate_lead * taper
}

/// If two captures share a tick, the rendered turn already used part of
/// that tick's displacement. Do not apply that part a second time.
pub(super) fn residual(late: f64, observed: f64, stale: bool) -> f64 {
    if !stale || late == 0.0 {
        return late;
    }
    if late * observed > 0.0 && late.abs() < observed.abs() {
        0.0
    } else {
        late - observed
    }
}

pub(super) fn smooth_angle(angle: f64, limit: f64) -> f64 {
    if limit > 0.0 {
        limit * (angle / limit).tanh()
    } else {
        0.0
    }
}

pub(super) fn single(from: &View, to: &View) -> [[f32; 4]; 4] {
    from.clip_to_clip_of(to).map(|row| row.map(|x| x as f32))
}

pub(super) fn matrices(source: &View, target: &View, previous: &View) -> Matrices {
    [
        single(target, source),
        single(source, target),
        single(target, previous),
    ]
}

/// First-person positional lead, bounded to two frames and 15 cm. A pure
/// rotation field must never see this translation.
pub(super) fn translation(
    previous: &View,
    current: &View,
    elapsed: u64,
    interval: u64,
) -> [f64; 3] {
    if interval == 0 || elapsed > 100_000_000 {
        return [0.0; 3];
    }
    let delta = std::array::from_fn(|i| current.to_world[3][i] - previous.to_world[3][i]);
    let distance = dot3(delta, delta).sqrt();
    if distance > 2.5 {
        return [0.0; 3];
    }
    let k = (elapsed as f64 / interval as f64)
        .min(2.0)
        .min(0.15 / distance.max(1e-12));
    delta.map(|v| v * k)
}

pub(super) fn translate(view: &mut View, delta: [f64; 3]) {
    for (i, d) in delta.into_iter().enumerate() {
        view.to_world[3][i] += d;
    }
    for i in 0..3 {
        view.from_world[3][i] = -dot3(axis(view, 3), axis(view, i));
    }
}

// At the near-world mask (0.75 m), require half a pixel of motion.
// Tequila's third axis is the camera BACK vector.
pub(super) fn visible_translation(delta: [f64; 3], view: &View, size: [u32; 2]) -> bool {
    let [x, y, back] = [0, 1, 2].map(|i| dot3(axis(view, i), delta));
    let dx = (view.to_clip[0][0] * x).abs() + back.abs();
    let dy = (view.to_clip[1][1] * y).abs() + back.abs();
    (dx * f64::from(size[0])).hypot(dy * f64::from(size[1])) >= 0.75 + back
}

#[cfg(test)]
mod tests {
    use super::super::tests::test_view;
    use super::*;

    #[test]
    fn slow_pan_validates_each_anchor_at_its_own_stamp() {
        let a = ConsumedInput {
            mouse_ts: 25_000_000,
            frame_ns: 100_000_000,
            ..Default::default()
        };
        for dt in [22_222_222, 33_333_333] {
            let b = ConsumedInput {
                frame_ns: a.frame_ns + dt,
                mouse_ts: 120_000_000,
                ..a
            };
            assert!(anchors_valid(a, b, b.mouse_ts, 150_000_000));
            assert!(!anchors_valid(a, b, 0, 150_000_000));
            assert!(!anchors_valid(
                a,
                ConsumedInput { generation: 2, ..b },
                b.mouse_ts,
                150_000_000
            ));
            assert!(!anchors_valid(a, b, b.mouse_ts, 230_000_000));
        }
        assert!(!fresh(101, 100));
    }

    #[test]
    fn calibrated_pan_remains_monotonic_at_30_and_45_fps() {
        use super::super::{CameraTuning, PoseTracker};
        for dt in [22_222_222, 33_333_333] {
            let mut tracker = PoseTracker::new(CameraTuning::parse(None, None));
            let mut c = ConsumedInput {
                mouse_ts: 25_000_000,
                frame_ns: 100_000_000,
                mouse_x: 100,
                first: true,
                scale: [0.001, 0.0],
                ..Default::default()
            };
            let first = test_view([0.0; 3], 0.0, 0.0);
            tracker.predict(&first, c, c.frame_ns, 0, false);
            for _ in 0..40 {
                tracker.mouse_yaw.measure(10.0, 0.01);
            }
            let mut last = 0.0;
            for step in 1..=12 {
                c.frame_ns += dt;
                c.mouse_ts = c.frame_ns - 1_000_000;
                c.mouse_x += 8;
                tracker.consumed = c;
                let yaw = step as f64 * 0.008;
                let view = test_view([0.0; 3], yaw, 0.0);
                for i in 1..=8 {
                    tracker.push_mouse(c.mouse_ts - (8 - i) * dt / 8, c.mouse_x - 8 + i as i64, 0);
                }
                let now = c.frame_ns + 12_000_000;
                for i in 1..=3 {
                    tracker.push_mouse(c.mouse_ts + i * dt / 8, c.mouse_x + i as i64, 0);
                }
                let prediction = tracker.predict(&view, c, now, 0, false);
                assert!(prediction.trusted && prediction.turn[0] > 0.0);
                let total = yaw + prediction.turn[0];
                assert!(total > last && total - last < 0.013);
                last = total;
            }
        }
    }

    #[test]
    fn phase_uses_only_recent_packets_before_the_delay_cutoff() {
        let history = (0..10)
            .map(|i| super::super::MouseSample {
                ts_ns: i * 4_000_000,
                x: i as i64,
                y: -(i as i64),
            })
            .collect();
        assert_eq!(phase(&history, 30_000_000), [0.0; 2]);
        assert_eq!(phase(&history, 33_000_000), [0.25, -0.25]);
        assert_eq!(phase(&history, 35_000_000), [0.5, -0.5]);
        assert_eq!(phase(&history, 42_000_000), [0.0; 2]);
    }

    #[test]
    fn phase_taper_and_stale_tick_do_not_snap_back() {
        for (counts, expected) in [(1.0, 1.3), (2.0, 2.3), (3.0, 3.15), (4.0, 4.0)] {
            for sign in [-1.0, 1.0] {
                let predicted = mouse_lead(counts * sign, 1.0, 1.0, counts * sign, 0.3 * sign);
                assert!((predicted - expected * sign).abs() < 1e-12);
            }
        }
        assert_eq!(residual(0.005, 0.006, true), 0.0);
        assert!((residual(0.008, 0.006, true) - 0.002).abs() < 1e-12);
        assert_eq!(residual(0.008, 0.006, false), 0.008);
    }

    #[test]
    fn radial_tanh_is_smooth_at_the_limit() {
        let limit = 0.03;
        let mut prev = 0.0;
        for n in 1..100 {
            let angle = n as f64 * 0.001;
            let out = smooth_angle(angle, limit);
            assert!(prev < out && out < limit && out < angle);
            prev = out;
        }
    }

    #[test]
    fn parallax_is_bounded_and_preserves_inverse_camera() {
        let early = test_view([0.0; 3], 0.0, 0.0);
        let mut now = test_view([1.0, 0.0, 0.0], 0.1, 0.2);
        let delta = translation(&early, &now, 20, 10);
        assert_eq!(delta, [0.15, 0.0, 0.0]);
        translate(&mut now, delta);
        for i in 0..3 {
            assert_eq!(dot3(axis(&now, 3), axis(&now, i)), -now.from_world[3][i]);
        }
        let half = 0.75 / 1920.0;
        assert!(!visible_translation(
            [0.99 * half, 0.0, 0.0],
            &early,
            [1920, 1080]
        ));
        assert!(visible_translation(
            [1.01 * half, 0.0, 0.0],
            &early,
            [1920, 1080]
        ));
    }
}
