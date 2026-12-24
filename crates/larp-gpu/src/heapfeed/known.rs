//! Exact CPU snapshots for the small, sparse writes in the mapped feed.
//! Only CPU-owned bytes are predictable. Never probe the WC mapping or
//! sample a gap from live title memory, which may already be a frame ahead.
//! A missing page just means we must send the original, unmerged copies.

const PAGE: usize = 4096;
const MAX_PAGES: usize = (16 << 20) / PAGE;
pub(super) const SMALL: usize = 1024;

enum Page {
    Unknown,
    Zero,
    Saved(Box<[u8; PAGE]>),
}

#[derive(Default)]
pub(super) struct Known {
    pages: Vec<Page>,
    saved: usize,
}

impl Known {
    pub(super) const fn new() -> Self {
        Self {
            pages: Vec::new(),
            saved: 0,
        }
    }

    /// Seed from the *same* bytes as the private mapped fill. Only store
    /// zero pages for free, reserving the bulk of the budget for hot pages.
    pub(super) fn seed(&mut self, bytes: &[u8]) {
        for data in bytes.as_chunks::<PAGE>().0 {
            self.pages.push(if *data == [0; PAGE] {
                Page::Zero
            } else if self.saved < MAX_PAGES / 4 {
                self.saved += 1;
                Page::Saved(Box::new(*data))
            } else {
                Page::Unknown
            });
        }
    }

    fn forget(&mut self, page: usize) {
        if matches!(self.pages[page], Page::Saved(_)) {
            self.saved -= 1;
        }
        self.pages[page] = Page::Unknown;
    }

    /// A large or unlocked transfer, or ownership passing to the GPU.
    pub(super) fn invalidate(&mut self, at: usize, len: usize) {
        let end = (at + len).div_ceil(PAGE).min(self.pages.len());
        for i in at / PAGE..end {
            self.forget(i);
        }
    }

    /// In FEED announcement order. Returns true only on exact equality
    /// across the entire range, including the two partial pages.
    pub(super) fn replace(&mut self, mut at: usize, mut src: &[u8]) -> bool {
        let mut same = true;
        while !src.is_empty() {
            let i = at / PAGE;
            let Some(page) = self.pages.get_mut(i) else {
                return false;
            };
            let off = at % PAGE;
            let n = src.len().min(PAGE - off);
            if matches!(page, Page::Zero) {
                if self.saved == MAX_PAGES {
                    *page = Page::Unknown;
                } else {
                    self.saved += 1;
                    *page = Page::Saved(Box::new([0; PAGE]));
                }
            }
            if let Page::Saved(data) = page {
                let dst = &mut data[off..off + n];
                if *dst != src[..n] {
                    same = false;
                    dst.copy_from_slice(&src[..n]);
                }
            } else {
                same = false;
            }
            at += n;
            src = &src[n..];
        }
        same
    }

    pub(super) fn covers(&self, a: usize, b: usize) -> bool {
        self.pages
            .get(a / PAGE..b.div_ceil(PAGE))
            .is_some_and(|pages| pages.iter().all(|p| !matches!(p, Page::Unknown)))
    }

    /// The planner already checked all these pages under the same lock.
    pub(super) fn copy(&self, mut at: usize, mut dst: &mut [u8]) {
        while !dst.is_empty() {
            let off = at % PAGE;
            let n = dst.len().min(PAGE - off);
            match &self.pages[at / PAGE] {
                Page::Zero => dst[..n].fill(0),
                Page::Saved(data) => dst[..n].copy_from_slice(&data[off..off + n]),
                Page::Unknown => unreachable!("unverified heap gap"),
            }
            at += n;
            dst = &mut dst[n..];
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cache_tracks_cross_page_overwrites_and_forgets_unknown_destinations() {
        let mut known = Known::new();
        let mut bytes = vec![0; PAGE * 4];
        bytes[2] = 9;
        known.seed(&bytes);
        for (at, value) in [(PAGE - 5, 1), (PAGE - 1, 2), (3 * PAGE + 1, 3)] {
            assert!(!known.replace(at, &[value; 92]));
            assert!(known.replace(at, &[value; 92]));
            bytes[at..at + 92].fill(value);
        }
        let mut result = vec![0; bytes.len()];
        known.copy(0, &mut result);
        assert_eq!(result, bytes);
        known.invalidate(PAGE - 1, 2);
        assert!(!known.replace(PAGE - 5, &[1; 92]));
        assert!(!known.covers(2 * PAGE - 1, 3 * PAGE));
        assert!(known.covers(2 * PAGE, 4 * PAGE));
        assert!(!known.covers(4 * PAGE - 1, 4 * PAGE + 1));
        known.saved = MAX_PAGES;
        assert!(!known.replace(2 * PAGE, &[0]));
        assert!(!known.covers(2 * PAGE, 3 * PAGE));
    }
}
