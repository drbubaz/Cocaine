//! The host copies of the title's depth textures that shaders also write,
//! made ahead of their first use (`LARP_DEPTH_COPIES_AHEAD=1`; off by
//! default).
//!
//! A title texture's host copy is made when something first uses it
//! (`crate::resource`), and such a texture gets a colour twin with it. The
//! title names 306 of them in one barrier call of the world's first frame,
//! whose thread then makes 612 textures one after another: 120 to 252 ms in
//! each of 77 loads, for the last list that frame waits for.
//!
//! With the switch on, a thread of its own makes them once the title has
//! created no more for a moment, each followed by a pause, so that a thread
//! of the title's that needs the driver gets its turn. What it makes is what
//! the first use would; a texture used before its turn is made there as
//! before. One the title creates and never uses holds card memory it would
//! not have held: the log line has the bytes.

use std::sync::{OnceLock, mpsc};
use std::time::{Duration, Instant};

use crate::cardmem::Figures;

/// The title is done creating such textures for now when it created none for
/// this long.
const QUIET: Duration = Duration::from_millis(250);
/// The pause behind each texture.
const PAUSE: Duration = Duration::from_millis(1);
/// What has to be free on the card for the next one: a load leaves far more,
/// a change of the render size in the world may not.
const ROOM: u64 = 4 << 30;

/// The title created the texture object at `texture`, depth that shaders
/// also write.
pub(crate) fn created(texture: usize) {
    static WORKER: OnceLock<Option<mpsc::Sender<usize>>> = OnceLock::new();
    let worker = WORKER.get_or_init(|| {
        if !crate::renderopt::enabled("LARP_DEPTH_COPIES_AHEAD") {
            return None;
        }
        let (tx, rx) = mpsc::channel();
        crate::pipeline::worker_builder().name("larp-depth-ahead".into()).spawn(move || work(&rx)).ok()?;
        Some(tx)
    });
    if let Some(worker) = worker {
        let _ = worker.send(texture);
    }
}

fn work(created: &mpsc::Receiver<usize>) {
    while let Some(textures) = batch(created, QUIET) {
        if !own_memory() {
            return;
        }
        let started = Instant::now();
        let (named, mut made, mut bytes) = (textures.len(), 0u32, 0u64);
        for texture in textures {
            if !room(crate::cardmem::figures()) {
                break;
            }
            if let Some(taken) = crate::resource::copy_ahead(texture) {
                made += 1;
                bytes += taken;
                std::thread::sleep(PAUSE);
            }
        }
        tracing::info!(
            created = named,
            made,
            mb = bytes >> 20,
            ms = started.elapsed().as_secs_f64() * 1e3,
            "depth textures shaders write: host copies and twins made ahead of their first use (LARP_DEPTH_COPIES_AHEAD)"
        );
    }
}

/// The textures created from now until none is for `quiet`; none at the end.
fn batch(created: &mpsc::Receiver<usize>, quiet: Duration) -> Option<Vec<usize>> {
    let mut all = vec![created.recv().ok()?];
    while let Ok(texture) = created.recv_timeout(quiet) {
        all.push(texture);
    }
    Some(all)
}

/// Whether each host copy has memory of its own, waited for until the card's
/// figures have settled it. Where the alias pool's copies share memory
/// (`crate::poolheap`) their places are laid out at the first one asked for,
/// and one the title creates after that gets none: nothing is asked for ahead.
fn own_memory() -> bool {
    for _ in 0..240 {
        if crate::cardmem::share_pool() {
            return false;
        }
        if crate::cardmem::alias_disabled() {
            return true;
        }
        std::thread::sleep(QUIET);
    }
    false
}

/// Whether the card has [`ROOM`]. Unknown figures: it has not.
fn room(figures: Option<Figures>) -> bool {
    figures.is_some_and(|f| f.budget != 0 && f.budget.saturating_sub(f.used) >= ROOM)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_batch_ends_when_the_title_creates_no_more_for_a_moment() {
        let (tx, rx) = mpsc::channel();
        for texture in [1, 2, 3] {
            tx.send(texture).unwrap();
        }
        assert_eq!(batch(&rx, Duration::ZERO), Some(vec![1, 2, 3]));
        tx.send(4).unwrap();
        drop(tx);
        // What was created before the end is still made.
        assert_eq!(batch(&rx, Duration::from_secs(60)), Some(vec![4]));
        assert_eq!(batch(&rx, Duration::from_secs(60)), None);
    }

    #[test]
    fn nothing_is_made_ahead_without_room_on_the_card() {
        let figures = |budget, used| Some(Figures { budget, system: budget, used });
        let budget = 14 << 30;
        assert!(room(figures(budget, budget - ROOM)));
        assert!(!room(figures(budget, budget - ROOM + 1)));
        assert!(!room(figures(budget, budget + 1)));
        assert!(!room(figures(0, 0)) && !room(None));
    }
}
