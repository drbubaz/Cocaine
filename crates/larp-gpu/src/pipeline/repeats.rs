//! What a pipeline the title creates has in common with those before it,
//! so that it is not worked out again each time.
//!
//! The title creates some 88,000 pipelines at a start, one after the other
//! on threads its loading stands behind (`super::created`): for each of its
//! shaders one in every state it may be drawn in. A creation needs the key
//! the pipeline has across runs (`super::make::key_of`), which hashes the
//! graphics state written out as text (`GraphicsState::describe`, some 120
//! values) behind the hashes of the shaders' containers. The text was made
//! again for every creation, though all of them have only some 1,600 states,
//! and the container of the creation before was hashed again for the next.
//!
//! Nothing is guessed: a text is found by all the bytes its state was read
//! from, and a container by comparing all of its bytes. The keys, and the
//! files that name pipelines by them, are the same either way.
//! `LARP_CREATE_REPEATS=0` makes both again every time.

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::{Arc, LazyLock, Mutex, OnceLock};

use super::Shader;

/// Texts kept at once, some 4 KB each with the bytes it was made from. The
/// title goes through fewer than 130 states at a time for most of its
/// creations, so little is made again after a full table was emptied.
const TEXTS: usize = 512;

/// Containers each creating thread remembers: the stages of two creations.
const CONTAINERS: usize = 4;

/// Texts by the bytes their states were read from.
type Texts = HashMap<Box<[u8]>, Arc<str>>;

static KNOWN: LazyLock<Mutex<Texts>> = LazyLock::new(Mutex::default);

thread_local! {
    /// This thread's last containers with where the title had them, the last
    /// used first.
    static LAST: RefCell<Vec<(usize, Arc<Shader>)>> = const { RefCell::new(Vec::new()) };
}

fn on() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    crate::perf_flags::env_bool_default_on(
        &ON,
        "LARP_CREATE_REPEATS",
        "state texts and containers found again for the title's next pipelines",
    )
}

/// The text of the graphics state read from `stream`, which `describe` makes
/// if it is not known.
pub(super) fn text(stream: &[u8], describe: impl FnOnce() -> String) -> Arc<str> {
    if !on() {
        return describe().into();
    }
    text_in(&KNOWN, stream, describe)
}

fn text_in(known: &Mutex<Texts>, stream: &[u8], describe: impl FnOnce() -> String) -> Arc<str> {
    let found = known.lock().unwrap_or_else(|e| e.into_inner()).get(stream).cloned();
    if let Some(text) = found {
        return text;
    }
    // Made outside the lock: the list's reader and the title both create.
    let text: Arc<str> = describe().into();
    let mut texts = known.lock().unwrap_or_else(|e| e.into_inner());
    if texts.len() >= TEXTS {
        texts.clear();
    }
    texts.insert(stream.into(), Arc::clone(&text));
    text
}

/// The shared container for `bytes`: one of this thread's last if the title
/// passes the same bytes from the same place, and `shader`'s otherwise. The
/// shader table lets go of none, so both are the same one.
pub(super) fn container(bytes: &[u8], shader: impl FnOnce() -> Arc<Shader>) -> Arc<Shader> {
    if !on() {
        return shader();
    }
    let place = bytes.as_ptr() as usize;
    let found = LAST.with_borrow_mut(|last| {
        let i = last.iter().position(|(at, s)| *at == place && s.container == bytes)?;
        last[..=i].rotate_right(1);
        Some(Arc::clone(&last[0].1))
    });
    if let Some(shader) = found {
        return shader;
    }
    let shader = shader();
    LAST.with_borrow_mut(|last| {
        last.truncate(CONTAINERS - 1);
        last.insert(0, (place, Arc::clone(&shader)));
    });
    shader
}

#[cfg(test)]
mod tests {
    use super::super::created::Record;
    use super::super::host::GraphicsState;
    use super::super::make::Pending;
    use super::*;

    /// A state and the record of it, read from subobjects as the title's
    /// stream has them: the type, then the data, in all `size` bytes.
    fn read(subobjects: &[(u32, usize, &[u32])]) -> (Arc<GraphicsState>, Record) {
        let mut graphics = GraphicsState::default();
        let mut record = Record::new(true);
        for &(kind, size, data) in subobjects {
            let mut bytes = vec![kind];
            bytes.extend_from_slice(data);
            bytes.resize(size.div_ceil(4), 0);
            // SAFETY: a whole subobject of `size` bytes.
            unsafe {
                assert!(graphics.read(kind, bytes.as_ptr().cast()));
                record.subobject(kind, bytes.as_ptr().cast(), size);
            }
        }
        (Arc::new(graphics), record)
    }

    #[test]
    fn a_known_text_gives_the_key_made_without_it() {
        let shaders = vec![
            super::super::shader("vertex", b"repeats: a vertex container"),
            super::super::shader("pixel", b"repeats: a pixel container"),
        ];
        // Blend, sample mask, rasterizer, topology, target formats, depth
        // format: each state differs from the first in one value.
        let states: [&[(u32, usize, &[u32])]; 6] = [
            &[(8, 336, &[0, 0, 1, 0, 5, 6, 1]), (9, 8, &[u32::MAX]), (10, 48, &[3, 1]), (14, 8, &[3]), (15, 40, &[28, 24]), (16, 8, &[45])],
            &[(8, 336, &[0, 0, 0, 0, 5, 6, 1]), (9, 8, &[u32::MAX]), (10, 48, &[3, 1]), (14, 8, &[3]), (15, 40, &[28, 24]), (16, 8, &[45])],
            &[(8, 336, &[0, 0, 1, 0, 5, 6, 1]), (9, 8, &[1]), (10, 48, &[3, 1]), (14, 8, &[3]), (15, 40, &[28, 24]), (16, 8, &[45])],
            &[(8, 336, &[0, 0, 1, 0, 5, 6, 1]), (9, 8, &[u32::MAX]), (10, 48, &[2, 1]), (14, 8, &[3]), (15, 40, &[28, 24]), (16, 8, &[45])],
            &[(8, 336, &[0, 0, 1, 0, 5, 6, 1]), (9, 8, &[u32::MAX]), (10, 48, &[3, 1]), (14, 8, &[3]), (15, 40, &[28, 10]), (16, 8, &[45])],
            &[],
        ];
        let mut keys = std::collections::HashSet::new();
        for _ in 0..3 {
            for state in states {
                let (graphics, record) = read(state);
                let made = Pending::new(shaders.clone(), Some(graphics.clone()));
                let found = Pending::of_stream(shaders.clone(), Some(graphics), record.state());
                assert_eq!(made.key(), found.key());
                keys.insert(found.key().to_owned());
            }
        }
        assert_eq!(keys.len(), states.len());
        // No stream (the plain descriptions) and no state: as before.
        let plain = Record::new(false);
        assert_eq!(
            Pending::of_stream(shaders.clone(), None, plain.state()).key(),
            Pending::new(shaders, None).key(),
        );
    }

    #[test]
    fn equal_bytes_take_one_text_and_a_full_table_starts_over() {
        let known = Mutex::new(Texts::new());
        let made = std::cell::Cell::new(0);
        let ask = |i: usize| {
            text_in(&known, &i.to_le_bytes(), || {
                made.set(made.get() + 1);
                format!("state {i}")
            })
        };
        assert!(Arc::ptr_eq(&ask(1), &ask(1)));
        assert_eq!((&*ask(1), &*ask(2), made.get()), ("state 1", "state 2", 2));
        for i in 0..3 * TEXTS + 1 {
            assert_eq!(&*ask(i), format!("state {i}"));
            assert!(known.lock().unwrap().len() <= TEXTS);
        }
    }

    #[test]
    fn a_container_is_found_only_by_the_same_bytes_in_the_same_place() {
        let hashed = std::cell::Cell::new(0);
        let ask = |bytes: &[u8]| {
            container(bytes, || {
                hashed.set(hashed.get() + 1);
                super::super::shader("vertex", bytes)
            })
        };
        let mut code = b"repeats: one container".to_vec();
        let first = ask(&code);
        assert!(Arc::ptr_eq(&first, &ask(&code)));
        assert_eq!(hashed.get(), 1);
        // The same bytes elsewhere: hashed, and the same shared one.
        let copy = code.clone();
        assert!(Arc::ptr_eq(&first, &ask(&copy)));
        assert_eq!(hashed.get(), 2);
        // Other bytes, or fewer, in the same place are another container.
        code[0] ^= 1;
        let changed = ask(&code);
        assert!(!Arc::ptr_eq(&first, &changed));
        assert_eq!(changed.container, code);
        assert_eq!(ask(&code[..7]).container, &code[..7]);
        assert_eq!(hashed.get(), 4);
        // Only the last few are remembered.
        let others: Vec<Vec<u8>> = (0..CONTAINERS as u8).map(|i| vec![b'r', i]).collect();
        for other in &others {
            ask(other);
        }
        let before = hashed.get();
        assert!(Arc::ptr_eq(&changed, &ask(&code)));
        assert_eq!(hashed.get(), before + 1);
        LAST.with_borrow(|last| assert_eq!(last.len(), CONTAINERS));
    }
}
