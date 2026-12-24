//! Copies back by way of the card's memory (`LARP_COPYBACK_STAGED=1`, off by
//! default).
//!
//! A copy of a texture straight into its readback buffer goes at the speed
//! of the bus, and nothing else runs on the host queue meanwhile: the
//! water's targets, 3 MB a frame, held it for 0.13 ms in a trace (PCIe 4
//! x16) with the card idle but for its copy engine. Here the host queue
//! copies them into a buffer in the card's own memory, and a copy queue of
//! this module's takes them on to the readback buffers behind the fence
//! signalled behind the submission's lists, while the host queue goes on.
//!
//! What `super::buffers` promises the title's readers stays: a flight with
//! such copies has run, for the relay that lands it, only once the copy
//! queue is done with them (`crate::host` `Flight::done_at`), so nothing
//! that tells the title that its submission ran comes ahead of the bytes.
//! The copies do not go on the uploads' queue, as every submission goes
//! behind that one: a host queue goes behind this one only ahead of a
//! straight copy into a buffer that one of these is still on its way to.
//!
//! The buffer holds the copies of [`PLACES`] submissions and is made before
//! the title starts, never while it plays. Copies too small to be worth the
//! second trip ([`WORTH`]), those of a submission that is waited for, and
//! any that find no place go straight into the readback buffers, as without
//! the switch.

use std::sync::atomic::{AtomicU64, Ordering::Relaxed};
use std::sync::{Mutex, MutexGuard, OnceLock};

use smallvec::SmallVec;
use windows::Win32::Graphics::Direct3D12::*;

use crate::allocators::Lease;
use crate::host::Host;

/// The submissions whose copies the buffer holds at once. One a frame has
/// enough to go this way; with the title further ahead of the card than this
/// the next go straight.
const PLACES: usize = 4;
/// Bytes of a place: a frame's targets of the water take 3.1 MB.
const PLACE: u64 = 4 << 20;
/// Bytes of a submission's copies from which they go this way. Fewer are
/// over the bus in some 20 us, and the second trip costs the submitting
/// thread a list and its sending.
const WORTH: u64 = 512 << 10;

fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    crate::perf_flags::env_bool_default_off(&ON, "LARP_COPYBACK_STAGED", "copies back by way of the card's memory")
}

/// A value per copy of a submission.
type Each<T> = SmallVec<[T; 16]>;

/// What the places hold.
#[derive(Default)]
struct Places {
    /// Per place the value the fence reaches once the copies in it have gone
    /// on (0: never used), and the readback buffers they go to.
    held: [(u64, Each<usize>); PLACES],
    /// The last value given out.
    sent: u64,
}

impl Places {
    /// A place whose copies have gone on, with the fence at `done`.
    fn free(&self, done: u64) -> Option<usize> {
        self.held.iter().position(|(value, _)| *value <= done)
    }

    /// The value the fence reaches once the last copy on its way into one of
    /// `to` has arrived; 0 if none is on its way.
    fn arriving(&self, to: &[usize], done: u64) -> u64 {
        let into = |held: &[usize]| held.iter().any(|buffer| to.contains(buffer));
        self.held.iter().filter(|(value, held)| *value > done && into(held)).map(|(value, _)| *value).max().unwrap_or(0)
    }

    /// Copies into `to` are sent by way of place `at`: the value the fence
    /// is to reach behind them.
    fn hold(&mut self, at: usize, to: Each<usize>) -> u64 {
        self.sent += 1;
        self.held[at] = (self.sent, to);
        self.sent
    }
}

/// Where copies of these sizes lie in a place, each where the copy of a
/// texture may begin. `None` if the place does not hold them.
fn lay(sizes: impl Iterator<Item = u64>) -> Option<Each<u64>> {
    let mut end = 0u64;
    sizes
        .map(|size| {
            let at = end.next_multiple_of(u64::from(D3D12_TEXTURE_DATA_PLACEMENT_ALIGNMENT));
            end = at.checked_add(size)?;
            (end <= PLACE).then_some(at)
        })
        .collect()
}

struct Staging {
    queue: ID3D12CommandQueue,
    /// Signalled on `queue` behind each submission's copies.
    fence: ID3D12Fence,
    /// [`PLACES`] times [`PLACE`] bytes in the card's memory.
    buffer: ID3D12Resource,
    places: Mutex<Places>,
}

// SAFETY: D3D12 queues, fences and buffers are free-threaded.
unsafe impl Send for Staging {}
// SAFETY: as above.
unsafe impl Sync for Staging {}

static STAGING: OnceLock<Option<Staging>> = OnceLock::new();

impl Staging {
    fn make(host: &Host) -> Option<Staging> {
        let buffer = host.uav_buffer(crate::hostmem::Pool::ReadBack, PLACES as u64 * PLACE)?;
        let desc = D3D12_COMMAND_QUEUE_DESC { Type: D3D12_COMMAND_LIST_TYPE_COPY, ..Default::default() };
        // SAFETY: plain creation.
        let made = unsafe {
            host.device.CreateCommandQueue(&desc).and_then(|queue| Ok((queue, host.device.CreateFence(0, D3D12_FENCE_FLAG_NONE)?)))
        };
        match made {
            Ok((queue, fence)) => Some(Staging { queue, fence, buffer, places: Mutex::default() }),
            Err(e) => {
                tracing::warn!(error = %e, "copies back: no copy queue for them, they go straight over the bus");
                None
            }
        }
    }

    fn places(&self) -> MutexGuard<'_, Places> {
        self.places.lock().unwrap_or_else(|e| e.into_inner())
    }
}

/// Makes the queue and the buffer ahead of the title, if they are wanted.
/// Nothing else makes them: a buffer made in play is a stutter.
pub(crate) fn prewarm() {
    if on() || crate::abtest::names("LARP_COPYBACK_STAGED") {
        STAGING.get_or_init(|| Staging::make(crate::host::host()?));
    }
}

/// The fence a flight with copies that went this way is done at.
pub(crate) fn fence() -> &'static ID3D12Fence {
    &STAGING.get().and_then(Option::as_ref).expect("copies went by way of the card's memory").fence
}

// ----- Counts -----

/// Since the start: submissions whose copies went this way, and their bytes;
/// those with enough to copy that found no place, or no room in it; those a
/// host queue waited for, so as not to overtake earlier copies.
const STAGED: usize = 0;
const BYTES: usize = 1;
const NO_PLACE: usize = 2;
const WAITED: usize = 3;
const N: usize = 4;
static EVER: [AtomicU64; N] = [const { AtomicU64::new(0) }; N];

// ----- The way -----

/// The copies of a submission by way of a place of the buffer: into it by
/// the submission's last list, on from it by the copy queue's.
pub(crate) struct Batch {
    staging: &'static Staging,
    place: usize,
    at: Each<u64>,
    to: Each<usize>,
    /// The copy queue's list, open.
    list: (Lease, ID3D12GraphicsCommandList),
}

/// Whether and how the copies `work` of a submission about to be sent to host
/// queue `queue`, and not waited for, go this way: each named by its readback
/// buffer (any number of its own) and its bytes. `None`: straight, behind
/// earlier copies still on their way into one of the same buffers. Under the
/// submission lock, as all of this module that sends is.
pub(super) fn plan(host: &Host, queue: usize, work: impl Iterator<Item = (usize, u64)> + Clone) -> Option<Batch> {
    let staging = STAGING.get()?.as_ref()?;
    let to: Each<usize> = work.clone().map(|(buffer, _)| buffer).collect();
    let bytes: u64 = work.clone().map(|(_, size)| size).sum();
    // SAFETY: a plain query.
    let done = unsafe { staging.fence.GetCompletedValue() };
    let (arriving, place) = {
        let places = staging.places();
        (places.arriving(&to, done), places.free(done))
    };
    // Few bytes too, behind others on their way: the queue keeps the order.
    if bytes >= WORTH && crate::abtest::pick("LARP_COPYBACK_STAGED", true) || arriving != 0 {
        if let Some(place) = place
            && let Some(at) = lay(work.map(|(_, size)| size))
            && let Some(list) = host.copy_list()
        {
            EVER[STAGED].fetch_add(1, Relaxed);
            EVER[BYTES].fetch_add(bytes, Relaxed);
            return Some(Batch { staging, place, at, to, list });
        }
        EVER[NO_PLACE].fetch_add(1, Relaxed);
    }
    if arriving != 0 {
        EVER[WAITED].fetch_add(1, Relaxed);
        host.behind_staged(queue, &staging.fence, arriving);
    }
    None
}

impl Batch {
    /// Copy `i` goes on into `to`, all of its `size` bytes: the buffer it
    /// goes into first, and where in it.
    pub(super) fn through(&self, i: usize, to: &ID3D12Resource, size: u64) -> (&'static ID3D12Resource, u64) {
        let at = self.place as u64 * PLACE + self.at[i];
        // SAFETY: our open list; both ranges lie in their buffers, of which
        // one is never released and the other not before the submission has
        // finished.
        unsafe { self.list.1.CopyBufferRegion(to, 0, &self.staging.buffer, at, size) };
        (&self.staging.buffer, at)
    }

    /// Sends the copies on, behind `value` of `fence`, signalled behind the
    /// submission's lists: the value of [`fence`] they have arrived at, and
    /// their list, for the caller to keep until then.
    pub(crate) fn send(self, fence: &ID3D12Fence, value: u64) -> windows::core::Result<(u64, (Lease, ID3D12GraphicsCommandList))> {
        let Self { staging, place, to, list, .. } = self;
        let arrived = staging.places().hold(place, to);
        // SAFETY: our queue, fences and list, whose recording ends here.
        unsafe {
            list.1.Close()?;
            staging.queue.Wait(fence, value)?;
            crate::residency::execute_ungated(&staging.queue, &[Some((*list.1).clone())]);
            staging.queue.Signal(&staging.fence, arrived)?;
        }
        Ok((arrived, list))
    }
}

/// The frame line (diagnostics; `super::report`).
#[cfg(feature = "diagnostics")]
pub(super) fn report(frames: f64) {
    static LAST: Mutex<[u64; N]> = Mutex::new([0; N]);
    if STAGING.get().is_none_or(Option::is_none) {
        return;
    }
    let ever: [u64; N] = std::array::from_fn(|i| EVER[i].load(Relaxed));
    let mut last = LAST.lock().unwrap_or_else(|e| e.into_inner());
    let per = |i: usize| (ever[i] - last[i]) as f64 / frames;
    tracing::debug!(
        "  copies back by way of the card's memory per frame (LARP_COPYBACK_STAGED): of {:.2} submissions, {:.2} MB; \
         straight as there was no place {:.2}, of them behind earlier ones into the same buffers {:.2}",
        per(STAGED),
        per(BYTES) / 1e6,
        per(NO_PLACE),
        per(WAITED),
    );
    *last = ever;
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn copies_lie_apart_where_a_texture_may_begin_and_end_inside_the_place() {
        // The water's targets of a frame: three region maps, sets A and B.
        let water = [262_144, 262_144, 262_144, 262_144, 524_288, 262_144, 65_536, 262_144, 32_768, 262_144, 32_768, 524_288, 32_768];
        let at = lay(water.into_iter()).expect("a frame's targets fit");
        assert_eq!(at.len(), water.len());
        for (i, &from) in at.iter().enumerate() {
            assert_eq!(from % 512, 0);
            let end = from + water[i];
            assert!(end <= at.get(i + 1).copied().unwrap_or(PLACE));
        }
        // An odd size moves only the next copy's start.
        assert_eq!(lay([80, 512, 1].into_iter()).unwrap().as_slice(), [0, 512, 1024]);
        // To the last byte, and not past it.
        assert!(lay([PLACE - 512, 512].into_iter()).is_some());
        assert!(lay([PLACE - 512, 513].into_iter()).is_none());
        assert!(lay([PLACE, 1].into_iter()).is_none());
        assert!(lay([1, u64::MAX].into_iter()).is_none());
    }

    #[test]
    fn a_place_is_taken_again_only_once_its_copies_have_gone_on() {
        let mut places = Places::default();
        for value in 1..=PLACES as u64 {
            let at = places.free(0).expect("a place not used yet");
            assert_eq!(places.hold(at, Each::from_slice(&[10 * value as usize])), value);
        }
        // The title is as far ahead as there are places.
        assert_eq!(places.free(0), None);
        let first = places.free(1).expect("the first submission's");
        assert_eq!(places.held[first].0, 1);
        assert_eq!(places.hold(first, Each::from_slice(&[99])), PLACES as u64 + 1);
        assert_eq!(places.free(1), None);
        // Any later value frees every place up to it.
        assert!(places.free(PLACES as u64).is_some_and(|at| at != first));
    }

    #[test]
    fn a_copy_straight_over_the_bus_waits_only_for_those_into_its_own_buffer() {
        let mut places = Places::default();
        places.hold(0, Each::from_slice(&[1, 2]));
        places.hold(1, Each::from_slice(&[2, 3]));
        places.hold(2, Each::from_slice(&[4]));
        // The newest one into the buffer, and none into another.
        assert_eq!(places.arriving(&[2], 0), 2);
        assert_eq!(places.arriving(&[1], 0), 1);
        assert_eq!(places.arriving(&[1, 4], 0), 3);
        assert_eq!(places.arriving(&[5], 0), 0);
        assert_eq!(places.arriving(&[], 0), 0);
        // What has arrived holds nothing back.
        assert_eq!(places.arriving(&[1], 1), 0);
        assert_eq!(places.arriving(&[2], 1), 2);
        assert_eq!(places.arriving(&[2, 4], 3), 0);
    }
}
