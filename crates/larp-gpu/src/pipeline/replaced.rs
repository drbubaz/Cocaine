//! What a replacement shader may store: exact DXIL fingerprints of
//! replacements whose store kinds were audited one by one, and, for every
//! other replacement, a bound read from its container.
//!
//! The fingerprints, [`classify`] and its raw-memory refusal are ported from
//! larp-more-better v0.6.3 (`crates/larp-gpu/src/pipeline/replaced.rs`,
//! GPL-3.0-or-later). [`Stores::ReadOnly`], [`classify_replacement`] and the
//! declared-UAV bound ([`declared_uavs`]) are Tequila's: replacements outside
//! the audit (the water, GI and lighting ones among them) get a kind from
//! what their container says they can reach instead of `Mixed`.
//!
//! Every answer is an upper bound. A kind is only ever narrowed by a proof
//! (an audited hash, a store scan of the module, the UAVs the container
//! declares with no descriptor-heap indexing); anything not understood is
//! [`Stores::Mixed`].

use larp_shader::emit::store_provenance::StoreProvenance;
use larp_shader::{Container, FourCC};

/// The unordered-access stores (and atomics) a shader can execute.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Stores {
    /// No UAV store or atomic at all.
    ReadOnly,
    /// Stores to buffers only: no texture (image) UAV is written.
    Buffer,
    /// Stores to textures only.
    Image,
    /// Both, or not known: what every unproven shader is.
    Mixed,
}

impl Stores {
    /// The kind that stores to buffers (`buffer`) and to images (`image`).
    pub(crate) const fn from_kinds(buffer: bool, image: bool) -> Self {
        match (buffer, image) {
            (false, false) => Stores::ReadOnly,
            (true, false) => Stores::Buffer,
            (false, true) => Stores::Image,
            (true, true) => Stores::Mixed,
        }
    }

    /// Whether a texture UAV (a depth texture's colour twin among them) may
    /// be written.
    pub(crate) const fn writes_images(self) -> bool {
        matches!(self, Stores::Image | Stores::Mixed)
    }

    /// Whether a buffer UAV (or memory by address) may be written.
    pub(crate) const fn writes_buffers(self) -> bool {
        matches!(self, Stores::Buffer | Stores::Mixed)
    }

    /// Whether nothing at all is stored.
    pub(crate) const fn is_read_only(self) -> bool {
        matches!(self, Stores::ReadOnly)
    }

    /// What two stages (or two shaders of one pipeline) store together.
    pub(crate) const fn union(self, other: Stores) -> Stores {
        Stores::from_kinds(
            self.writes_buffers() || other.writes_buffers(),
            self.writes_images() || other.writes_images(),
        )
    }

    /// The kinds both bounds allow: each bound holds, so their meet does.
    const fn within(self, bound: Stores) -> Stores {
        Stores::from_kinds(
            self.writes_buffers() && bound.writes_buffers(),
            self.writes_images() && bound.writes_images(),
        )
    }

    /// The kind a translated or scanned shader's provenance proves
    /// (`larp_shader::emit::store_provenance`). Root UAVs, the fault ring
    /// and memory by address are buffers; an atomic with neither kind
    /// named, and any flag not known here, is [`Stores::Mixed`].
    pub(crate) fn of_provenance(p: &StoreProvenance) -> Stores {
        type P = StoreProvenance;
        const BUFFER: u16 = P::STORES_ROOT_UAV
            | P::STORES_FIXED_TABLE_BUF
            | P::STORES_ROOT_INDEXED_BUF
            | P::STORES_DYNAMIC_HEAP_BUF
            | P::STORES_RAW_MEMORY_ADDR
            | P::STORES_FAULT_RING;
        const IMAGE: u16 = P::STORES_FIXED_TABLE_IMG | P::STORES_ROOT_INDEXED_IMG | P::STORES_DYNAMIC_HEAP_IMG;
        let flags = p.store_flags;
        if flags == 0 {
            return Stores::ReadOnly;
        }
        let (buffer, image) = (flags & BUFFER != 0, flags & IMAGE != 0);
        if flags & !(BUFFER | IMAGE | P::HAS_ATOMICS) != 0 || !(buffer || image) {
            return Stores::Mixed;
        }
        Stores::from_kinds(buffer, image)
    }
}

const VERIFIED_BUFFERS: &[&str] = &[
    "07832293fcb31c47d1cb4b107ed3748ede73bbe9120102c1f5d4c8085df98985",
    "159a4abcbdaa9464212b83c5aa8ec22ed7af36dbbb26396bbd767c047e7666b9",
    "2973b8becf578b8c14c16e4d81fa7640ef45467fedb407bc3b358179af7c471b",
    "4d40de285866ef59b1cab515c89471398e5cabe7d055114fe75a9be4f0a84e42",
    "862ee1753f13a62d1276f9231a15558654f35ce80f95b42bb198fc4849f1079d",
    "891e7b8e8b2adb39bd1e20fe5dc8f5ec63c78162f41e220c0ec4b96bfe6d0768",
    "b2909bc5102ccd0d58c726e2d36150172186d7a0dbe0640e1c43ded5a450dc6d",
    "bc50da06e56649740e848a5c8a8dd92af64d40bbbbfefe090209a4c7e6578468",
    "c2ef7cbbc4c69c4b4a0bd0680942e8c7bba8f603ff3e0e2196cd58ab83d7019e",
    "c5ab4671e2825f2428c76855ee6a6ca6a1a1efb7354c014240c5e7a99a3a80b6",
    "cd4d74dc2632bc898491e30f4b055244ce1c4f9e34cfa4ce3c8b4494ce7bccef",
    "f08927154cd8ff0b786f1a4c861a9812678982a193d88d0c72748becec669af5",
    "f436ef21a1df2f39e369ac72085a05e6997e26cc027661f1b96305a655d80a89",
    "fc2956dbe27a671683f3e82f0a42d72674f0086af3dce37a4a28321c650437a2",
];

const VERIFIED_IMAGES: &[&str] = &[
    "012faa624dceb4d85b9049df0fb4d1106116833a5dbf430fba515d9a8b0d9ad1",
    "051c4936bd9604faa6e524c2a06068c7d1646101cf82461e0ba3c3dcad0b115a",
    "14cf2034f609983c0f9b918f44daa1a4e9c04ee799d98ea8dfb06d030c3199ca",
    "23bc3846a596ae75e8ab439dc533426b83113355586f92a8e68ca0bfb1044f53",
    "2aa7d9cc06073303999be8b4930141a1dc767f41d92ddc1b5e2fbe49e41dda0c",
    "4d1620a3a51a0ee5aa9a671897acef9125c37502e00474353585c205a73d785b",
    "5378858300bbc9c75973561fe0b7c4fb9b37c279233b01fd1eeedeb75c29c560",
    "57126d3b106dde5ccb277c8717a3b9cc897a946ce6a530381f6ac0ca65c27ced",
    "620537ea9bf8bc4d16adbc32e84b45c41fb0621c87d7c13681b8f0ab2b806168",
    "64a8c2fe16f5522104159cfa4f7b1048b6bfd2cb2bafa7989f339a2298b0186d",
    "66b9ed4cfb72f8a46d17acd5cbbe2d846947c0e37d65f96dd5bc05afc30d51e6",
    "9872885d6a144a04a71ca357852bff49d2b549142b1d2514f38ecd7f00a5eeb3",
    "9c39f32f4c4916a389a1e115ce16e4330f0283dbe3085dd989e2bd853a56ea5b",
    "af07feeb961e1be96e23298d7a8af9be5d938999f5c50251fcb2d7e2b72b3ac5",
    "af701e1218837ea3dce5d45a6ce5cbaa2f5141a9cb547b0cf317867bda624f0f",
    "bfa01d3ee22b6eac52f5eb57149482fcac63366f458da3f55ec8cb70dff18c7a",
    "c06413356eb83f908e880f5e96524d98c7726301b3253189afe8c269aa475bd6",
    "ca4ccc9d476704ba82af9b8593d4d1d5d8eaf05a9bec61bfc37dd6167400a020",
    "cd508f40a85374e1e034b4ddbd2fcc457484f093a8a2c34f41a51420db4663c6",
    "d2ef49c44f821ccd11d1319511570744001b39e02e7ed98195a30aeaf8b3a220",
    "d48db7596ab85f01eb658904ceb8fac0824079785c495723cdb6110cc5dfbd94",
    "ee82bf3eaee94138095582f4c65de12967250268ac7c935ebeaca647752f4453",
    "f1599fa380bb50d80afeb5b4f1100585f7a83c9b892b4d3b3ac1100314d458e4",
    "f2e3bc7b08e81c9e33db90a21e7fe7b75979c851c489e653b6e2a871291bbccb",
    "f3e6287d25f10281dca56aab559adb35d4b014d54de0242e901ff58b60ce7515",
    "f72105da77053f88d9ee7902e301cc284e09f3c06b0d0308a7d8201f7cbe33bd",
];

const VERIFIED_BOTH: &[&str] = &[
    "63ffc760e8c0b64c4712bafca685cf54b5e68397616c7fdb1ee81c52dfabd889",
    "6da964bb72c183bd80a5de3b94f30440125c632409ce300c541957607afd54ca",
];

fn classify_hash(hash: &str) -> Option<Stores> {
    if VERIFIED_BUFFERS.binary_search(&hash).is_ok() {
        Some(Stores::Buffer)
    } else if VERIFIED_IMAGES.binary_search(&hash).is_ok() {
        Some(Stores::Image)
    } else if VERIFIED_BOTH.binary_search(&hash).is_ok() {
        Some(Stores::Mixed)
    } else {
        None
    }
}

/// The audited kind of a replacement container `dxil`: the BLAKE3 of its
/// DXIL part among the audited fingerprints, for a program that does not
/// bind title memory by address (`SLOT_MEMORY` in `ROOT_CBV_SPACE`).
pub(crate) fn classify(dxil: &[u8]) -> Option<Stores> {
    let container = Container::parse(dxil).ok()?;
    if !no_raw_memory(&container)? {
        return None;
    }
    let part = container.part(FourCC::DXIL)?.data;
    classify_hash(blake3::hash(part).to_hex().as_str())
}

/// The kind of any replacement container `dxil`, never unanswered: the
/// audited kind where [`classify`] knows it; otherwise the module's store
/// scan (`StoreProvenance::scan_dxil`, which is `unknown` and so
/// [`Stores::Mixed`] for anything it cannot read) met with what the
/// container declares it can reach ([`declared_uavs`]). Not a container:
/// [`Stores::Mixed`].
pub(crate) fn classify_replacement(dxil: &[u8]) -> Stores {
    if let Some(audited) = classify(dxil) {
        return audited;
    }
    let Ok(container) = Container::parse(dxil) else {
        return Stores::Mixed;
    };
    let scanned = Stores::of_provenance(&StoreProvenance::scan_dxil(dxil));
    match declared_uavs(&container) {
        Some(declared) => scanned.within(declared),
        None => scanned,
    }
}

/// `D3D_SHADER_REQUIRES_RESOURCE_DESCRIPTOR_HEAP_INDEXING` in `SFI0`.
const RESOURCE_HEAP_INDEXING: u64 = 0x0200_0000;

/// The PSV0 resource types (`PSVResourceType`) of UAVs: typed, raw,
/// structured and structured with a counter.
const UAV_TYPED: u32 = 6;
const UAV_LAST: u32 = 9;
/// The PSV0 resource kind (`DXIL::ResourceKind`) of a typed buffer.
const KIND_TYPED_BUFFER: u32 = 10;

/// The store kinds a container's declared UAVs bound: a buffer kind for a
/// raw, structured or typed-buffer UAV (or title memory bound by address),
/// an image kind for a typed UAV of any texture dimension, both for a
/// typed UAV whose dimension PSV0 does not record (its first version).
///
/// A DXIL shader reaches a UAV only through a handle: one of a binding the
/// container declares (`createHandle`, `createHandleFromBinding`, both in
/// PSV0) or one taken from the descriptor heap (`createHandleFromHeap`,
/// shader model 6.6, which sets the heap-indexing flag in `SFI0`). `None`
/// where the heap may be indexed (shader model 6.6 or later with no `SFI0`
/// or with the flag), and for any part not understood.
fn declared_uavs(container: &Container<'_>) -> Option<Stores> {
    let program = container.part(FourCC::DXIL)?.data;
    let version = u32::from_le_bytes(program.get(0..4)?.try_into().ok()?);
    let (major, minor) = ((version >> 4) & 0xf, version & 0xf);
    if (major, minor) >= (6, 6) {
        let features = container.part(FourCC::SFI0)?.data;
        let flags = u64::from_le_bytes(features.get(0..8)?.try_into().ok()?);
        if flags & RESOURCE_HEAP_INDEXING != 0 {
            return None;
        }
    }
    let psv = container.part(FourCC::PSV0)?.data;
    let word = |at: usize| Some(u32::from_le_bytes(psv.get(at..at.checked_add(4)?)?.try_into().ok()?));
    let info = word(0)? as usize;
    let at_count = info.checked_add(4)?;
    let count = word(at_count)? as usize;
    let (mut buffer, mut image) = (false, false);
    if count != 0 {
        let stride = word(at_count.checked_add(4)?)? as usize;
        let start = at_count.checked_add(8)?;
        let end = start.checked_add(count.checked_mul(stride)?)?;
        if stride < 16 || end > psv.len() {
            return None;
        }
        let memory = u32::from(larp_shader::emit::SLOT_MEMORY);
        for at in (start..end).step_by(stride) {
            let (ty, space, first, last) = (word(at)?, word(at + 4)?, word(at + 8)?, word(at + 12)?);
            if ty == 0 || ty > UAV_LAST || first > last {
                return None;
            }
            if space == larp_shader::emit::ROOT_CBV_SPACE && first <= memory && memory <= last {
                buffer = true;
            }
            match ty {
                UAV_TYPED => match (stride >= 24).then(|| word(at + 16)).flatten() {
                    Some(KIND_TYPED_BUFFER) => buffer = true,
                    // Texture1D through TextureCubeArray, and the
                    // sampler-feedback textures.
                    Some(1..=9 | 17 | 18) => image = true,
                    _ => (buffer, image) = (true, true),
                },
                7..=UAV_LAST => buffer = true,
                _ => {}
            }
        }
    }
    Some(Stores::from_kinds(buffer, image))
}

/// Ported from larp-more-better v0.6.3: whether no binding of `container`
/// names title memory by address (`None`: PSV0 not understood).
fn no_raw_memory(container: &Container<'_>) -> Option<bool> {
    let psv = container.part(FourCC::PSV0)?.data;
    let word = |at: usize| {
        Some(u32::from_le_bytes(
            psv.get(at..at.checked_add(4)?)?.try_into().ok()?,
        ))
    };
    let info = word(0)? as usize;
    let count = word(info.checked_add(4)?)? as usize;
    if count == 0 {
        return Some(true);
    }
    let stride = word(info.checked_add(8)?)? as usize;
    let start = info.checked_add(12)?;
    let end = start.checked_add(count.checked_mul(stride)?)?;
    if stride < 16 || end > psv.len() {
        return None;
    }
    let memory = u32::from(larp_shader::emit::SLOT_MEMORY);
    for at in (start..end).step_by(stride) {
        if word(at + 4)? == larp_shader::emit::ROOT_CBV_SPACE
            && word(at + 8)? <= memory
            && memory <= word(at + 12)?
        {
            return Some(false);
        }
    }
    Some(true)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn audited_fingerprints_have_exactly_one_store_kind() {
        for (list, expected, count) in [
            (VERIFIED_BUFFERS, Stores::Buffer, 14),
            (VERIFIED_IMAGES, Stores::Image, 26),
            (VERIFIED_BOTH, Stores::Mixed, 2),
        ] {
            assert_eq!(list.len(), count);
            assert!(list.windows(2).all(|w| w[0] < w[1]));
            for hash in list {
                assert_eq!(classify_hash(hash), Some(expected));
            }
        }
        assert_eq!(classify_hash(&"0".repeat(64)), None);
        assert_eq!(classify(b"short container"), None);
    }

    /// A PSV0 resource record: type, space, bounds and (version 2) kind.
    fn record(ty: u32, space: u32, first: u32, last: u32, kind: Option<u32>) -> Vec<u8> {
        let mut r: Vec<u8> = [ty, space, first, last].iter().flat_map(|w| w.to_le_bytes()).collect();
        if let Some(kind) = kind {
            r.extend(kind.to_le_bytes());
            r.extend(0u32.to_le_bytes());
        }
        r
    }

    fn psv(records: &[Vec<u8>]) -> Vec<u8> {
        const INFO: u32 = 24;
        let mut p = INFO.to_le_bytes().to_vec();
        p.extend(std::iter::repeat_n(0u8, INFO as usize));
        p.extend((records.len() as u32).to_le_bytes());
        if let Some(first) = records.first() {
            p.extend((first.len() as u32).to_le_bytes());
            for r in records {
                p.extend(r);
            }
        }
        p
    }

    /// A DXIL part of shader model `major.minor` (not a module the store
    /// scan reads: what it cannot read it bounds as `Mixed`).
    fn dxil(major: u32, minor: u32) -> Vec<u8> {
        let mut d = ((5 << 16) | (major << 4) | minor).to_le_bytes().to_vec();
        d.extend([0u8; 28]);
        d
    }

    fn container(parts: &[([u8; 4], Vec<u8>)]) -> Vec<u8> {
        let header = 0x20 + 4 * parts.len();
        let mut offsets = Vec::new();
        let mut body = Vec::new();
        for (fourcc, data) in parts {
            offsets.push((header + body.len()) as u32);
            body.extend(fourcc);
            body.extend((data.len() as u32).to_le_bytes());
            body.extend(data);
        }
        let total = header + body.len();
        let mut c = b"DXBC".to_vec();
        c.extend([0u8; 16]);
        c.extend(1u16.to_le_bytes());
        c.extend(0u16.to_le_bytes());
        c.extend((total as u32).to_le_bytes());
        c.extend((parts.len() as u32).to_le_bytes());
        for o in offsets {
            c.extend(o.to_le_bytes());
        }
        c.extend(body);
        c
    }

    fn shader(model: (u32, u32), sfi0: Option<u64>, records: &[Vec<u8>]) -> Vec<u8> {
        let mut parts = vec![(*b"DXIL", dxil(model.0, model.1)), (*b"PSV0", psv(records))];
        if let Some(flags) = sfi0 {
            parts.push((*b"SFI0", flags.to_le_bytes().to_vec()));
        }
        container(&parts)
    }

    #[test]
    fn replacements_outside_the_audit_are_bounded_by_their_declared_uavs() {
        let srv = record(3, 0, 0, 3, Some(2));
        let rw_structured = record(8, 0, 0, 0, Some(12));
        let rw_typed_buffer = record(UAV_TYPED, 0, 1, 1, Some(KIND_TYPED_BUFFER));
        let rw_texture = record(UAV_TYPED, 0, 2, 2, Some(2));
        let rw_feedback = record(UAV_TYPED, 0, 3, 3, Some(17));
        // Reads only: nothing is stored.
        assert_eq!(classify_replacement(&shader((6, 0), None, std::slice::from_ref(&srv))), Stores::ReadOnly);
        assert_eq!(classify_replacement(&shader((6, 0), None, &[])), Stores::ReadOnly);
        // Buffers only, however typed.
        assert_eq!(
            classify_replacement(&shader((6, 5), None, &[srv.clone(), rw_structured.clone(), rw_typed_buffer.clone()])),
            Stores::Buffer
        );
        // A texture UAV of any dimension, sampler feedback among them.
        assert_eq!(classify_replacement(&shader((6, 0), None, std::slice::from_ref(&rw_texture))), Stores::Image);
        assert_eq!(classify_replacement(&shader((6, 0), None, std::slice::from_ref(&rw_feedback))), Stores::Image);
        assert_eq!(classify_replacement(&shader((6, 0), None, &[rw_structured.clone(), rw_texture.clone()])), Stores::Mixed);
    }

    #[test]
    fn declared_uavs_never_bound_what_they_cannot_see() {
        let rw_structured = record(8, 0, 0, 0, Some(12));
        // A typed UAV of PSV0's first version has no dimension: both kinds.
        assert_eq!(classify_replacement(&shader((6, 0), None, &[record(UAV_TYPED, 0, 0, 0, None)])), Stores::Mixed);
        // Shader model 6.6 may index the heap: without SFI0, or with the
        // flag, nothing is bounded.
        assert_eq!(classify_replacement(&shader((6, 6), None, std::slice::from_ref(&rw_structured))), Stores::Mixed);
        assert_eq!(
            classify_replacement(&shader((6, 7), Some(RESOURCE_HEAP_INDEXING), std::slice::from_ref(&rw_structured))),
            Stores::Mixed
        );
        assert_eq!(classify_replacement(&shader((6, 6), Some(0), std::slice::from_ref(&rw_structured))), Stores::Buffer);
        // Title memory bound by address counts as a buffer store.
        let memory = u32::from(larp_shader::emit::SLOT_MEMORY);
        let by_address = record(4, larp_shader::emit::ROOT_CBV_SPACE, memory, memory, Some(11));
        assert_eq!(classify_replacement(&shader((6, 0), None, &[by_address])), Stores::Buffer);
        // Malformed records and containers give no bound.
        assert_eq!(classify_replacement(&shader((6, 0), None, &[record(42, 0, 0, 0, Some(2))])), Stores::Mixed);
        assert_eq!(classify_replacement(&shader((6, 0), None, &[record(8, 0, 4, 1, Some(12))])), Stores::Mixed);
        assert_eq!(classify_replacement(b"not a container"), Stores::Mixed);
        assert_eq!(classify_replacement(&container(&[(*b"DXIL", dxil(6, 0))])), Stores::Mixed);
    }

    #[test]
    fn provenance_flags_map_to_kinds_and_unknown_is_mixed() {
        type P = StoreProvenance;
        let with = |flags: u16| P { store_flags: flags, accesses_resources: true, written_table_uavs: Vec::new() };
        assert_eq!(Stores::of_provenance(&P::no_stores()), Stores::ReadOnly);
        assert_eq!(Stores::of_provenance(&P::unknown()), Stores::Mixed);
        assert_eq!(Stores::of_provenance(&with(P::STORES_ROOT_UAV)), Stores::Buffer);
        assert_eq!(Stores::of_provenance(&with(P::STORES_FIXED_TABLE_BUF | P::HAS_ATOMICS)), Stores::Buffer);
        assert_eq!(Stores::of_provenance(&with(P::STORES_FAULT_RING)), Stores::Buffer);
        assert_eq!(Stores::of_provenance(&with(P::STORES_DYNAMIC_HEAP_IMG)), Stores::Image);
        assert_eq!(Stores::of_provenance(&with(P::STORES_FIXED_TABLE_BUF | P::STORES_FIXED_TABLE_IMG)), Stores::Mixed);
        // An atomic of no named kind, or a flag not known here: anything.
        assert_eq!(Stores::of_provenance(&with(P::HAS_ATOMICS)), Stores::Mixed);
        assert_eq!(Stores::of_provenance(&with(1 << 12)), Stores::Mixed);
    }

    #[test]
    fn kinds_join_and_meet_conservatively() {
        use Stores::*;
        let all = [ReadOnly, Buffer, Image, Mixed];
        for a in all {
            assert_eq!(a.union(ReadOnly), a);
            assert_eq!(a.union(Mixed), Mixed);
            assert_eq!(a.within(Mixed), a);
            assert_eq!(a.within(ReadOnly), ReadOnly);
            for b in all {
                assert_eq!(a.union(b), b.union(a));
                let joined = a.union(b);
                assert!(joined.writes_buffers() >= a.writes_buffers() && joined.writes_images() >= a.writes_images());
                let met = a.within(b);
                assert!(met.writes_buffers() <= a.writes_buffers() && met.writes_images() <= b.writes_images());
            }
        }
        assert_eq!(Buffer.union(Image), Mixed);
        assert!(!Buffer.writes_images() && Image.writes_images() && ReadOnly.is_read_only());
    }
}
