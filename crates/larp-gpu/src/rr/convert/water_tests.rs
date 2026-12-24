//! The pass that keeps the title's water and the conversion that uses it up, one behind the other on the software
//! device.

use std::mem::ManuallyDrop;

use super::super::water::{Out, Pipeline, Read, bytes};
use super::*;

const W: usize = 20;
/// (Neither side fills whole tiles.)
const H: usize = 12;
const SIZE: [u32; 2] = [W as u32, H as u32];
/// The bytes of a row in the copies' buffers.
const ROW: usize = 512;
type Grid<T> = [[T; W]; H];

/// The scene's depth.
const GROUND: f32 = 0.5;
const FRONT: f32 = 0.6;
/// The scene's normal, as bytes, and its gloss: a roughness of 1/3, as 21 of the water's 63.
const NORMAL: [u8; 3] = [0x34, 0xa2, 0x91];
const GLOSS: u8 = 170;
const ALIKE: [u8; 4] = [NORMAL[0], NORMAL[1], NORMAL[2], 0xc0 | 21];

/// The water's two textures, and the roughness the title's pass adds.
#[derive(Clone)]
struct Water {
    surface: Grid<[u8; 4]>,
    depth: Grid<f32>,
    bias: f32,
}

impl Water {
    /// Water in front of the scene at `at` alone, with this surface.
    fn at(at: &[(usize, usize)], surface: [u8; 4]) -> Water {
        let mut water = Water { surface: [[[0; 4]; W]; H], depth: [[0.0; W]; H], bias: 0.0 };
        for &(x, y) in at {
            water.surface[y][x] = surface;
            water.depth[y][x] = FRONT;
        }
        water
    }
}

enum Step {
    /// The title's pass over this water at a frame count, with so many groups, and ours behind it.
    Keep(u32, u32, Water),
    /// The same without a buffer.
    Look(u32, u32),
    /// The conversion at a frame count.
    Convert(u32),
}

/// What a conversion wrote.
struct Seen {
    albedo: Grid<[f32; 4]>,
    specular: Grid<[f32; 4]>,
    normals: Grid<[f32; 4]>,
    hit: Grid<f32>,
}

impl Seen {
    fn texel(&self, (x, y): (usize, usize)) -> ([f32; 4], [f32; 4], [f32; 4], f32) {
        (self.albedo[y][x], self.specular[y][x], self.normals[y][x], self.hit[y][x])
    }

    /// The texels that are not as in `other`.
    fn changed(&self, other: &Seen) -> Vec<(usize, usize)> {
        let all = (0..H).flat_map(|y| (0..W).map(move |x| (x, y)));
        all.filter(|&at| self.texel(at) != other.texel(at)).collect()
    }
}

fn half(bits: u16) -> f32 {
    let (exponent, mantissa) = (i32::from(bits >> 10 & 31), f32::from(bits & 1023));
    let size = if exponent == 0 { mantissa * 2f32.powi(-24) } else { (1024.0 + mantissa) * 2f32.powi(exponent - 25) };
    if bits >> 15 == 0 { size } else { -size }
}

struct Bench {
    device: ID3D12Device,
    list: ID3D12GraphicsCommandList,
    held: Vec<ID3D12Resource>,
}

impl Bench {
    fn make(&mut self, heap: D3D12_HEAP_TYPE, desc: &D3D12_RESOURCE_DESC, state: D3D12_RESOURCE_STATES) -> ID3D12Resource {
        let heap = D3D12_HEAP_PROPERTIES { Type: heap, ..Default::default() };
        let mut made: Option<ID3D12Resource> = None;
        // SAFETY: plain creation into our own out value.
        unsafe { self.device.CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, desc, state, None, &mut made) }.unwrap();
        let made = made.unwrap();
        self.held.push(made.clone());
        made
    }

    fn plain(&mut self, heap: D3D12_HEAP_TYPE, bytes: usize, state: D3D12_RESOURCE_STATES) -> ID3D12Resource {
        let desc = D3D12_RESOURCE_DESC { Flags: D3D12_RESOURCE_FLAG_NONE, ..crate::poolheap::buffer_desc(bytes as u64) };
        self.make(heap, &desc, state)
    }

    fn writable(&mut self, bytes: u64) -> ID3D12Resource {
        self.make(D3D12_HEAP_TYPE_DEFAULT, &crate::poolheap::buffer_desc(bytes), D3D12_RESOURCE_STATE_COMMON)
    }

    fn upload<T: Copy>(&mut self, rows: &[T], pitch: usize) -> ID3D12Resource {
        let buffer = self.plain(D3D12_HEAP_TYPE_UPLOAD, pitch * rows.len(), D3D12_RESOURCE_STATE_GENERIC_READ);
        let mut data = std::ptr::null_mut();
        // SAFETY: the buffer holds as many rows of `pitch` bytes.
        unsafe {
            buffer.Map(0, None, Some(&mut data)).unwrap();
            for (i, row) in rows.iter().enumerate() {
                data.cast::<u8>().add(i * pitch).cast::<T>().write_unaligned(*row);
            }
            buffer.Unmap(0, None);
        }
        buffer
    }

    fn texture(&mut self, format: DXGI_FORMAT, state: D3D12_RESOURCE_STATES) -> ID3D12Resource {
        let desc = D3D12_RESOURCE_DESC {
            Dimension: D3D12_RESOURCE_DIMENSION_TEXTURE2D,
            Width: W as u64,
            Height: H as u32,
            DepthOrArraySize: 1,
            MipLevels: 1,
            Format: format,
            SampleDesc: DXGI_SAMPLE_DESC { Count: 1, Quality: 0 },
            Flags: D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS,
            ..Default::default()
        };
        self.make(D3D12_HEAP_TYPE_DEFAULT, &desc, state)
    }

    /// A copy between a texture and a buffer of rows, `up` into the texture.
    fn copy(&self, texture: &ID3D12Resource, buffer: &ID3D12Resource, up: bool) {
        // SAFETY: an open list and live resources, which `held` keeps; the buffer has a row's room for each.
        unsafe {
            let picture = D3D12_TEXTURE_COPY_LOCATION {
                pResource: ManuallyDrop::new(Some(texture.clone())),
                Type: D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 { SubresourceIndex: 0 },
            };
            let rows = D3D12_TEXTURE_COPY_LOCATION {
                pResource: ManuallyDrop::new(Some(buffer.clone())),
                Type: D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT,
                Anonymous: D3D12_TEXTURE_COPY_LOCATION_0 {
                    PlacedFootprint: D3D12_PLACED_SUBRESOURCE_FOOTPRINT {
                        Offset: 0,
                        Footprint: D3D12_SUBRESOURCE_FOOTPRINT {
                            Format: texture.GetDesc().Format,
                            Width: W as u32,
                            Height: H as u32,
                            Depth: 1,
                            RowPitch: ROW as u32,
                        },
                    },
                },
            };
            let (to, from) = if up { (&picture, &rows) } else { (&rows, &picture) };
            self.list.CopyTextureRegion(to, 0, 0, 0, from, None);
            drop(ManuallyDrop::into_inner(picture.pResource));
            drop(ManuallyDrop::into_inner(rows.pResource));
        }
    }

    fn turn(&self, texture: &ID3D12Resource, from: D3D12_RESOURCE_STATES, to: D3D12_RESOURCE_STATES) {
        // SAFETY: an open list and a live texture in state `from`.
        unsafe { self.list.ResourceBarrier(&[crate::host::transition(texture, from, to)]) };
    }

    /// A texture that shaders read.
    fn picture<T: Copy>(&mut self, format: DXGI_FORMAT, texels: &Grid<T>) -> ID3D12Resource {
        let (texture, rows) = (self.texture(format, D3D12_RESOURCE_STATE_COPY_DEST), self.upload(texels, ROW));
        self.copy(&texture, &rows, true);
        self.turn(&texture, D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_ALL_SHADER_RESOURCE);
        texture
    }

    /// The buffer that holds what a pass wrote into `texture` once the list has run.
    fn back(&mut self, texture: &ID3D12Resource) -> ID3D12Resource {
        let rows = self.plain(D3D12_HEAP_TYPE_READBACK, ROW * H, D3D12_RESOURCE_STATE_COPY_DEST);
        self.turn(texture, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
        self.copy(texture, &rows, false);
        rows
    }
}

/// The rows of a buffer the card has written.
fn rows<T: Copy, const N: usize>(buffer: &ID3D12Resource) -> [T; N] {
    let mut data = std::ptr::null_mut();
    // SAFETY: a readback buffer of `N` rows whose list has run.
    unsafe {
        buffer.Map(0, None, Some(&mut data)).unwrap();
        let read = std::array::from_fn(|y| data.cast::<u8>().add(y * ROW).cast::<T>().read_unaligned());
        buffer.Unmap(0, None);
        read
    }
}

/// The conversions of `steps`, recorded one behind the other as [`record`] and `rr/water.rs` do it, and the count of the
/// last frame with water in view; `None` without the software device.
fn run(steps: &[Step]) -> Option<(Vec<Seen>, u32)> {
    use windows::Win32::Graphics::Direct3D::D3D_FEATURE_LEVEL_11_0;
    use windows::Win32::Graphics::Dxgi::{CreateDXGIFactory1, IDXGIAdapter, IDXGIFactory4};
    let mut device: Option<ID3D12Device> = None;
    // SAFETY: a private software adapter and a live typed out-parameter.
    unsafe {
        let adapter = CreateDXGIFactory1::<IDXGIFactory4>().ok()?.EnumWarpAdapter::<IDXGIAdapter>().ok()?;
        D3D12CreateDevice(&adapter, D3D_FEATURE_LEVEL_11_0, &mut device).ok()?;
    }
    let device = device?;
    // A reflectance as the water's: `specular` as it is.
    let map = Map::parse(super::super::BUILT_IN).unwrap();
    let kinds = Kinds { specular: 1, fold_clean: false, water: true, ..Kinds::of(&map) };
    let (keeps, converts) = (Pipeline::new(&device).unwrap(), Made::new(&device, kinds).unwrap());
    // SAFETY: every object lives through the blocking wait at the end.
    unsafe {
        let direct = D3D12_COMMAND_LIST_TYPE_DIRECT;
        let queue: ID3D12CommandQueue =
            device.CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC { Type: direct, ..Default::default() }).unwrap();
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(direct).unwrap();
        let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, direct, &allocator, None).unwrap();
        let argument = D3D12_INDIRECT_ARGUMENT_DESC { Type: D3D12_INDIRECT_ARGUMENT_TYPE_DISPATCH, ..Default::default() };
        let desc = D3D12_COMMAND_SIGNATURE_DESC {
            ByteStride: crate::indirect::PART_BYTES as u32,
            NumArgumentDescs: 1,
            pArgumentDescs: &argument,
            NodeMask: 0,
        };
        let mut signature: Option<ID3D12CommandSignature> = None;
        device.CreateCommandSignature(&desc, None::<&ID3D12RootSignature>, &mut signature).unwrap();
        let signature = signature.unwrap();
        // The title's views, then the conversions'.
        let views = D3D12_DESCRIPTOR_HEAP_DESC {
            Type: D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV,
            NumDescriptors: VIEWS * steps.len() as u32,
            Flags: D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE,
            NodeMask: 0,
        };
        let heap: ID3D12DescriptorHeap = device.CreateDescriptorHeap(&views).unwrap();
        list.SetDescriptorHeaps(&[Some(heap.clone())]);
        let increment = device.GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV) as usize;

        let mut bench = Bench { device: device.clone(), list: list.clone(), held: Vec::new() };
        let (kept, seen) = (bench.writable(bytes(SIZE)), bench.writable(256));
        let run = bench.upload(&[[SIZE[0].div_ceil(GROUP), SIZE[1].div_ceil(GROUP), 1]], 256);
        let one = bench.upload(&[[1u32; 3]], 256);
        let ground = bench.picture(DXGI_FORMAT_R8G8B8A8_UNORM, &[[[200u8, 100, 50, 0]; W]; H]);
        let [n0, n1, n2] = NORMAL;
        let normals = bench.picture(DXGI_FORMAT_R8G8B8A8_UNORM, &[[[GLOSS, n0, n1, n2]; W]; H]);
        let specular = bench.picture(DXGI_FORMAT_R32G32B32A32_FLOAT, &[[[0.02f32, 0.02, 0.02, 0.0]; W]; H]);
        let scene = bench.picture(DXGI_FORMAT_R32_FLOAT, &[[GROUND; W]; H]);
        let inputs = [&ground, &normals, &normals, &specular].map(|texture| Input { texture, view_format: 0 });
        let depth = DepthInput { texture: &scene, format: DXGI_FORMAT_R32_FLOAT, planes: [0.1, 1000.0], inverted: true };
        // A camera, so that no two texels are seen at one angle.
        let axes: [[f32; 4]; 4] = std::array::from_fn(|i| std::array::from_fn(|j| if i == j { 1.0 } else { 0.0 }));
        let view = super::super::View { world_to_view: axes, view_to_world: axes, position: [0.0; 3], scale: [0.8, 1.4] };

        let mut written = Vec::new();
        for (slot, step) in steps.iter().enumerate() {
            let at = slot_offset(slot, increment);
            let gpu = |i: usize| D3D12_GPU_DESCRIPTOR_HANDLE {
                ptr: heap.GetGPUDescriptorHandleForHeapStart().ptr + (at + i * increment) as u64,
            };
            let (frame, groups, water) = match step {
                Step::Convert(frame) => {
                    let out = GUIDES.map(|guide| bench.texture(guide.format(), D3D12_RESOURCE_STATE_UNORDERED_ACCESS));
                    let present = out.each_ref().map(Some);
                    let table = make_views(
                        &device, &heap, slot, &inputs, None, None, Some(&depth), &[None, None], None, Some(&kept), &present,
                    );
                    let mut words = constants(SIZE, Some(view), None, false, Some((depth.planes, depth.inverted)));
                    words[15] |= FLAG_WATER;
                    words[20] = *frame;
                    list.ResourceBarrier(&[crate::host::uav_barrier_for(&kept)]);
                    list.SetComputeRootSignature(&converts.root);
                    list.SetPipelineState(&converts.pso);
                    list.SetComputeRoot32BitConstants(0, words.len() as u32, words.as_ptr().cast(), 0);
                    list.SetComputeRootDescriptorTable(1, table);
                    list.Dispatch(SIZE[0].div_ceil(GROUP), SIZE[1].div_ceil(GROUP), 1);
                    list.ResourceBarrier(&[crate::host::uav_barrier_for(&kept)]);
                    written.push([0, 1, 2, 3].map(|i| bench.back(&out[i])));
                    continue;
                }
                Step::Keep(frame, groups, water) => (*frame, *groups, Some(water)),
                Step::Look(frame, groups) => (*frame, *groups, None),
            };
            let shown = water.cloned().unwrap_or_else(|| Water::at(&[(0, 0)], ALIKE));
            let surface = bench.picture(DXGI_FORMAT_R8G8B8A8_UNORM, &shown.surface);
            let depth = bench.picture(DXGI_FORMAT_R32_FLOAT, &shown.depth);
            for (i, texture) in [&surface, &depth].into_iter().enumerate() {
                let cpu = heap.GetCPUDescriptorHandleForHeapStart().ptr + at + i * increment;
                device.CreateShaderResourceView(texture, None, D3D12_CPU_DESCRIPTOR_HANDLE { ptr: cpu });
            }
            let mut title = [0.0f32; 192];
            title[0x264 / 4] = shown.bias;
            let read = Read {
                surface: gpu(0),
                depth: gpu(1),
                constants: bench.upload(&[title], 768).GetGPUVirtualAddress(),
                size: SIZE,
            };
            let count = bench.upload(&[[groups, 1, 1]], 256);
            let out = match water {
                Some(_) => Out { kept: &kept, seen: &seen, run: &run, size: SIZE },
                None => Out { kept: &seen, seen: &seen, run: &one, size: [0, 0] },
            };
            keeps.record(&list, &read, &out, frame, &signature, (&count, 0));
            // (Two of ours in a row are frames apart in the title.)
            list.ResourceBarrier(&[&kept, &seen].map(crate::host::uav_barrier_for));
        }
        let last = bench.plain(D3D12_HEAP_TYPE_READBACK, ROW, D3D12_RESOURCE_STATE_COPY_DEST);
        bench.turn(&seen, D3D12_RESOURCE_STATE_UNORDERED_ACCESS, D3D12_RESOURCE_STATE_COPY_SOURCE);
        list.CopyBufferRegion(&last, 0, &seen, 0, 4);
        list.Close().unwrap();
        queue.ExecuteCommandLists(&[Some(windows::core::Interface::cast(&list).unwrap())]);
        queue.Signal(&fence, 1).unwrap();
        fence.SetEventOnCompletion(1, Default::default()).unwrap();
        device.GetDeviceRemovedReason().unwrap();

        let colour = |buffer| rows::<[[u16; 4]; W], H>(buffer).map(|row| row.map(|texel| texel.map(half)));
        let read = written.iter().map(|[albedo, specular, normals, hit]| Seen {
            albedo: colour(albedo),
            specular: colour(specular),
            normals: colour(normals),
            hit: rows::<[u16; W], H>(hit).map(|row| row.map(half)),
        });
        Some((read.collect(), rows::<u32, 1>(&last)[0]))
    }
}

/// Runs `test` in a process of its own (`true`: it did, and passed). The software device, one for the whole process, reads a
/// null pointer now and then when these lists run beside another test's, which ended the whole test program.
fn alone(test: &str) -> bool {
    crate::texevents::registry_tests::run_isolated(&format!("rr::convert::water_tests::{test}"))
}

#[test]
fn water_in_front_has_guides_of_its_own() {
    if alone("water_in_front_has_guides_of_its_own") {
        return;
    }
    // In whole tiles and in those the picture's edges cut.
    let places = [(3, 2), (8, 0), (19, 0), (0, 11), (19, 11)];
    let mut alike = Water::at(&places, ALIKE);
    // Not in front, and what is no water.
    (alike.surface[4][9], alike.depth[4][9]) = (ALIKE, 0.4);
    (alike.surface[4][13], alike.depth[4][13]) = (ALIKE, 1.5);
    alike.depth[4][12] = FRONT;
    alike.surface[4][14] = ALIKE;
    // The scene's depth with the water in it, but for the rounding.
    (alike.surface[5][9], alike.depth[5][9]) = (ALIKE, GROUND * 0.9995);
    // Another normal, straight up, and calm.
    let up = Water::at(&places, [0xff, 0xf7, 0x7f, 0xc0]);
    let Some((seen, last)) =
        run(&[Step::Convert(9), Step::Keep(10, 4, alike), Step::Convert(10), Step::Keep(11, 1, up), Step::Convert(11)])
    else {
        return;
    };
    let [ground, alike, up] = &seen[..] else { panic!("three conversions") };
    assert_eq!(last, 11);
    assert_eq!((ground.albedo[0][0][3], ground.hit[0][0]), (1.0, 64.0), "the scene's guides");
    assert_ne!(ground.specular[2][3], ground.specular[11][19], "no two texels are seen at one angle");

    let mut changed = places.to_vec();
    changed.push((9, 5));
    changed.sort_by_key(|&(x, y)| (y, x));
    assert_eq!(alike.changed(ground), changed);
    for &at in &changed {
        // Water with the ground's normal, roughness and reflectance differs in the rest alone.
        let (_, specular, normal, _) = ground.texel(at);
        assert_eq!(alike.texel(at), ([0.0, 0.0, 0.0, 1.0], specular, normal, 0.0), "at {at:?}");
    }
    assert_eq!(up.changed(ground).len(), places.len());
    for at in places {
        let (_, specular, [x, y, z, roughness], _) = up.texel(at);
        assert!(x.abs() < 1e-3 && y.abs() < 1e-3 && z > 0.999 && roughness == 0.0, "{:?}", up.texel(at));
        assert!(specular[0] > 0.0 && specular[0] < 1.0 && specular[0] == specular[2]);
    }
}

#[test]
fn water_is_used_once_and_only_by_its_own_frame() {
    if alone("water_is_used_once_and_only_by_its_own_frame") {
        return;
    }
    let place = [(3, 2), (19, 11)];
    let water = || Water::at(&place, ALIKE);
    let Some((seen, last)) = run(&[
        Step::Convert(19),
        Step::Keep(20, 1, water()),
        Step::Convert(20),
        Step::Convert(21),
        // Recorded ahead of its own frame's water, and as late as it can be.
        Step::Keep(31, 1, water()),
        Step::Convert(30),
        Step::Keep(32, 1, water()),
        Step::Convert(34),
        // Left by a frame without a conversion.
        Step::Keep(40, 1, water()),
        Step::Convert(43),
        // The title's pass finds no water: ours does not run.
        Step::Keep(50, 0, water()),
        Step::Convert(50),
        // It finds some, elsewhere: the tile's texels go, the other tile's do too.
        Step::Keep(51, 1, water()),
        Step::Keep(52, 1, Water::at(&[(4, 2)], ALIKE)),
        Step::Convert(52),
    ]) else {
        return;
    };
    let ground = &seen[0];
    let changed: Vec<_> = seen[1..].iter().map(|s| s.changed(ground)).collect();
    let own = place.to_vec();
    assert_eq!(changed, [own.clone(), vec![], own.clone(), own, vec![], vec![], vec![(4, 2)]]);
    assert_eq!(last, 52);
}

#[test]
fn the_water_takes_the_roughness_the_titles_pass_adds() {
    if alone("the_water_takes_the_roughness_the_titles_pass_adds") {
        return;
    }
    let mut water = Water::at(&[(1, 1), (2, 1), (3, 1)], ALIKE);
    water.surface[1][1][3] = 0;
    water.surface[1][3][3] = 63;
    water.bias = 0.25;
    let Some((seen, _)) = run(&[Step::Keep(5, 1, water), Step::Convert(5)]) else { return };
    let roughness = [1, 2, 3].map(|x| (seen[0].normals[1][x][3] * 255.0).round());
    assert_eq!(roughness, [64.0, 149.0, 255.0]);
}

#[test]
fn without_a_buffer_the_pass_says_only_whether_water_is_in_view() {
    if alone("without_a_buffer_the_pass_says_only_whether_water_is_in_view") {
        return;
    }
    let Some((seen, last)) = run(&[Step::Convert(5), Step::Look(6, 3), Step::Look(7, 0), Step::Convert(7)]) else { return };
    assert!(seen[1].changed(&seen[0]).is_empty());
    assert_eq!(last, 6);
}
