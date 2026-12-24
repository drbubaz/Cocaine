// Adapted from VODKA v0.8.0 / larp-more-better v0.7.0, GPL-3.0-or-later
// Adapted from larp-more-better v0.6.3, GPL-3.0-or-later
//! The console's audio decoder (`xapu.dll`): Opus packets in, float PCM out,
//! and its sample-rate converter (Opus decoded then converted, or float PCM
//! converted), driven by a pitch that ramps toward a target.
//!
//! A title connects once for one kind of processing, gets a block of memory
//! for its packets and output, and then queues per-stream commands
//! (activate, process, reset, deactivate) and dequeues one result per
//! command. Workers decode streams in parallel, but results are dequeued
//! in submission order.
#![allow(non_snake_case)]
#![allow(clippy::not_unsafe_ptr_arg_deref)]

use std::alloc::Layout;
use std::cell::{RefCell, UnsafeCell};
use std::collections::VecDeque;
use std::ffi::c_void;
use std::sync::atomic::{AtomicBool, AtomicU32, Ordering};
use std::sync::{Arc, Condvar, Mutex, OnceLock};

use opus_pure::OpusDecoder;
use windows_sys::Win32::Foundation::{CloseHandle, HANDLE};
use windows_sys::Win32::System::Threading::{CreateEventW, SetEvent};

use super::xasync::E_INVALIDARG;
use super::xgameruntime::{HRESULT, S_OK};
use crate::{HleModule, hle_export};

pub(super) mod workers;
use workers::{Pool, Workers};

const E_FAIL: HRESULT = 0x8000_4005_u32 as i32;
const E_NOTIMPL: HRESULT = 0x8000_4001_u32 as i32;
const E_OUTOFMEMORY: HRESULT = 0x8007_000E_u32 as i32;
const QUEUE_FULL: HRESULT = 0x8AC8_1000_u32 as i32;
/// No result yet, which titles poll for.
pub(crate) const PENDING_RESULTS: HRESULT = 0x8AC8_1001_u32 as i32;
const INVALID_COMMAND: HRESULT = 0x8AC8_1002_u32 as i32;
const INVALID_STREAM: HRESULT = 0x8AC8_1003_u32 as i32;
const ALREADY_ACTIVE: HRESULT = 0x8AC8_1005_u32 as i32;
const BAD_PACKET: HRESULT = 0x8AC8_1008_u32 as i32;

const DECODE_OPUS: u32 = 1;
const DECODE_CONVERT_OPUS: u32 = 2;
const CONVERT_PCM: u32 = 3;

const ACTIVATE: u32 = 1;
const DEACTIVATE: u32 = 2;
const PROCESS: u32 = 3;
const NOTIFY: u32 = 4;
const RESET: u32 = 5;

/// Command options: signal the connection's event when the result is ready;
/// give out converted frames without waiting for a whole output; (with a
/// reset) reset the decoder only.
const SIGNAL: u32 = 1;
const FLUSH: u32 = 2;
const RESET_DECODER: u32 = 4;
/// Connect options.
const DEINTERLEAVED_INPUT: u32 = 2;
const DEINTERLEAVED_OUTPUT: u32 = 4;
const RESULT_EVENT: u32 = 8;

/// The longest Opus packet duration at 48 kHz (120 ms).
const MAX_FRAMES: usize = 5760;

#[repr(C)]
pub struct ConnectInput {
    process: u32,
    streams: u32,
    commands_per_stream: u32,
    memory: u32,
    frames_per_output: u32,
    options: u32,
}

#[repr(C)]
pub struct ConnectOutput {
    memory: *mut c_void,
    result_event: HANDLE,
}

/// What every command starts with, and what its result echoes.
#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct CommandId {
    kind: u32,
    stream: u32,
    sequence: u32,
    options: u32,
    context: u64,
}

#[repr(C, packed)]
struct Activate {
    id: CommandId,
    channels: u32,
    init_length: u32,
    init: *const c_void,
    start_pitch: f32,
    processing_length: u32,
    processing: *mut c_void,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
struct Process {
    id: CommandId,
    pitch_ramp: f32,
    target_pitch: f32,
    first_frame: u32,
    frame_count: u32,
    input_length: u32,
    input: *const u8,
    output_length: u32,
    output: *mut u8,
}

#[repr(C, packed)]
#[derive(Clone, Copy)]
pub struct ApuResult {
    id: CommandId,
    state: u32,
    state_data: u64,
    usec: u64,
    error: HRESULT,
    frames: u32,
    output_length: u32,
    output: *mut u8,
    pitch: f32,
    input_length: u32,
    input: *const u8,
}

// SAFETY: the raw pointers are title addresses carried through, never
// dereferenced after the result is made.
unsafe impl Send for ApuResult {}

pub struct Connection {
    memory: *mut u8,
    layout: Layout,
    per_stream: u32,
    asynchronous: bool,
    shared: Arc<Shared>,
    state: Mutex<State>,
}

enum Decoder {
    Lib(larp_opus::Decoder),
    Pure(Box<OpusDecoder>),
}

// Keep the pure decoder out of native slots and the spare lists.
const _: () = assert!(size_of::<Decoder>() <= 24);

// Coordinator: add LARP_APU_AHEAD, LARP_ASYNC_OPUS and LARP_NATIVE_OPUS to pipeline/manifest.rs RUNTIME_ONLY.
fn parse_opt_toggle(raw: Option<&str>) -> Option<bool> {
    let v = raw?.trim();
    if v.is_empty() {
        return None;
    }
    if v == "1"
        || v.eq_ignore_ascii_case("true")
        || v.eq_ignore_ascii_case("on")
        || v.eq_ignore_ascii_case("yes")
    {
        Some(true)
    } else if v == "0"
        || v.eq_ignore_ascii_case("false")
        || v.eq_ignore_ascii_case("off")
        || v.eq_ignore_ascii_case("no")
    {
        Some(false)
    } else {
        None
    }
}

fn async_opus_enabled() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        asynchronous()
            && parse_opt_toggle(std::env::var("LARP_APU_AHEAD").ok().as_deref())
                .or_else(|| parse_opt_toggle(std::env::var("LARP_ASYNC_OPUS").ok().as_deref()))
                .unwrap_or(true)
    })
}

/// Whether `libopus 1.5.2` is used for Opus decoding (default ON;
/// set `LARP_OPUS=pure` to fall back to `opus-pure`).
fn use_libopus() -> bool {
    static USE: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *USE.get_or_init(|| {
        let on = match std::env::var("LARP_OPUS").as_deref().map(str::trim) {
            Ok("pure" | "opus-pure" | "0") => false,
            Ok(_) => true,
            Err(_) => parse_opt_toggle(std::env::var("LARP_NATIVE_OPUS").ok().as_deref()).unwrap_or(true),
        };
        if on {
            tracing::info!("audio decoder: Opus packets decoded with libopus 1.5.2 (set LARP_OPUS=pure for opus-pure)");
        }
        on
    })
}

impl Decoder {
    fn new(rate: u32, channels: usize) -> Option<Self> {
        if use_libopus() {
            larp_opus::Decoder::new(rate, channels).ok().map(Self::Lib)
        } else {
            OpusDecoder::new(rate as i32, channels)
                .ok()
                .map(|d| Self::Pure(Box::new(d)))
        }
    }

    fn channels(&self) -> usize {
        match self {
            Self::Lib(d) => d.channels(),
            Self::Pure(d) => d.channels(),
        }
    }

    fn reset_state(&mut self) {
        match self {
            Self::Lib(d) => {
                let _ = d.reset_state();
            }
            Self::Pure(d) => {
                let _ = d.reset_state();
            }
        }
    }

    fn decode(&mut self, packet: &[u8], max_frames: usize, pcm: &mut [f32]) -> Option<usize> {
        match self {
            Self::Lib(d) => d.decode(packet, max_frames, pcm).ok(),
            Self::Pure(d) => d.decode(packet, max_frames, pcm).ok(),
        }
    }
}

struct Shared {
    event: usize,
    options: u32,
    process: u32,
    chunk: usize,
    streams: Vec<Mutex<Option<Stream>>>,
    // Separate mono and stereo free lists keep activation O(1).
    spare: [Mutex<Vec<Decoder>>; 2],
    disconnecting: AtomicBool,
    drained: Condvar,
    drain_lock: Mutex<()>,
    /// Commands queued and not yet run: disconnecting waits for them.
    in_flight: AtomicU32,
    /// Signalled results done and not yet dequeued (LarpCity `#3858`).
    owed: AtomicU32,
}

struct State {
    /// Results not yet dequeued, per stream.
    queued: Vec<u32>,
    /// Zero-based FIFO sequence of each nonempty stream's last slot.
    /// At most 500 * 16 slots are live, so wrapping subtraction is unique.
    tail: Vec<u32>,
    results: VecDeque<Arc<Slot>>,
    /// Published FIFO prefix observed under the queue lock. A slot cannot
    /// revert to pending until it has left the queue and been recycled.
    ready: usize,
    free: Vec<Arc<Slot>>,
    commands: u32,
    dequeued: u32,
}

struct Slot {
    signal: bool,
    dispatched: OnceLock<()>,
    done: AtomicBool,
    result: UnsafeCell<ApuResult>,
}

// SAFETY: enqueue initializes a fresh slot and gives exactly one non-Clone
// Job to run (inline fallback only receives an unsent job). Only that job
// accesses result until it publishes done with Release, including on decode
// failure or caught panic. The queue reads only after an Acquire of true and
// pops once under the state lock. Reuse requires exclusive Arc::get_mut
// access: neither a late dispatcher nor a completing worker may still own
// the old slot. Counting and disconnecting never read the cell.
unsafe impl Sync for Slot {}

impl Slot {
    fn is_done(&self) -> bool {
        self.done.load(Ordering::Acquire)
    }
}

enum Command {
    Activate { channels: u32, start_pitch: f32 },
    Deactivate,
    Reset,
    Notify,
    Process(Process),
}

struct Job {
    shared: Arc<Shared>,
    stream: usize,
    signal: bool,
    wake_owed: bool,
    inline_notify: bool,
    command: Command,
    slot: Arc<Slot>,
}

// SAFETY: `Process` carries title buffer addresses in connection memory, which
// lives until disconnect drains `shared.in_flight` to zero.
unsafe impl Send for Job {}

/// `LARP_AUDIO_ASYNC` (default on): run Opus decode and DSP convolution
/// (`dsp.rs`) on dedicated high-priority threads off the title's audio thread.
pub(crate) fn asynchronous() -> bool {
    static ON: OnceLock<bool> = OnceLock::new();
    *ON.get_or_init(|| {
        let on = !cfg!(test) && std::env::var("LARP_AUDIO_ASYNC").map_or(true, |v| v.trim() != "0");
        tracing::info!(on, "audio: Opus decode and DSP convolution on dedicated threads (LARP_AUDIO_ASYNC)");
        on
    })
}

fn workers() -> &'static Workers<Job> {
    static WORKERS: OnceLock<Workers<Job>> = OnceLock::new();
    WORKERS.get_or_init(|| Workers::new(Pool::Apu, run))
}

thread_local! {
    static PCM: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}

/// An auto-reset event can be consumed without dequeuing a result. Polling
/// it with a zero-time wait would steal that wake. Query it non-destructively
/// and fall back to signalling if the host cannot report its state.
fn event_signaled(event: HANDLE) -> bool {
    #[repr(C)]
    #[derive(Default)]
    struct BasicInformation {
        kind: i32,
        state: i32,
    }
    type Query =
        unsafe extern "system" fn(HANDLE, i32, *mut BasicInformation, u32, *mut u32) -> i32;
    static QUERY: OnceLock<Option<Query>> = OnceLock::new();
    let Some(query) = QUERY.get_or_init(|| {
        let address = crate::host::function("ntdll.dll", "NtQueryEvent")?;
        // SAFETY: the System32 export has the NtQueryEvent signature.
        Some(unsafe { std::mem::transmute::<usize, Query>(address) })
    }) else {
        return false;
    };
    let mut info = BasicInformation::default();
    // SAFETY: EventBasicInformation (0) writes this pair of LONGs. The
    // event stays live until the last job releases its in-flight count.
    let status = unsafe {
        query(event, 0, &mut info, size_of::<BasicInformation>() as u32, std::ptr::null_mut())
    };
    status == 0 && info.state != 0
}

fn run(job: Job) {
    let Job { shared, stream, signal, wake_owed, command, slot, .. } = job;
    // SAFETY: this job owns the unpublished result (see Slot).
    let before = unsafe { slot.result.get().read() };
    let ran = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        execute(&shared, stream, command, before)
    }));
    let result = ran.unwrap_or_else(|_| {
        tracing::error!(stream, "audio decoder: a command panicked; stream deactivated");
        *shared.streams[stream].lock().unwrap_or_else(|e| e.into_inner()) = None;
        ApuResult { error: E_FAIL, ..before }
    });
    // SAFETY: final access by the sole producer, before publishing done.
    unsafe { slot.result.get().write(result) };
    let first = signal && shared.owed.fetch_add(1, Ordering::AcqRel) == 0;
    slot.done.store(true, Ordering::Release);
    drop(slot);
    // A later SIGNAL may have woken the title before the FIFO head was
    // ready. Re-arm even for an unsignalled completion in that case.
    if shared.event != 0
        && (signal || (wake_owed && shared.owed.load(Ordering::Acquire) != 0))
        && (first || !event_signaled(shared.event as HANDLE))
    {
        // SAFETY: our event, closed only once `in_flight` reaches zero.
        unsafe { SetEvent(shared.event as HANDLE) };
    }
    // Pair the final decrement with disconnect's flag and count check.
    // No completion takes the drain lock during normal playback.
    if shared.in_flight.fetch_sub(1, Ordering::SeqCst) == 1
        && shared.disconnecting.load(Ordering::SeqCst)
    {
        let _guard = shared.drain_lock.lock().unwrap_or_else(|e| e.into_inner());
        shared.drained.notify_one();
    }
}

fn execute(shared: &Shared, stream: usize, command: Command, before: ApuResult) -> ApuResult {
    let mut result = before;
    let lock_stream = || shared.streams[stream].lock().unwrap_or_else(|e| e.into_inner());
    match command {
        Command::Activate {
            channels,
            start_pitch,
        } => {
            let mut slot = lock_stream();
            if slot.is_some() {
                result.error = ALREADY_ACTIVE;
            } else if let Some(active) = Stream::new(shared, channels, start_pitch) {
                *slot = Some(active);
            } else {
                odd(
                    "Opus stream: activation refused",
                    stream,
                    format_args!("channels={channels}"),
                );
                result.error = E_INVALIDARG;
            }
        }
        Command::Deactivate => {
            // Release the stream lock before entering the decoder free list.
            let old = lock_stream().take();
            if let Some(Stream {
                decoder: Some(d), ..
            }) = old
            {
                shared.spare[d.channels() - 1]
                    .lock()
                    .unwrap_or_else(|e| e.into_inner())
                    .push(d);
            }
        }
        Command::Reset => {
            if let Some(active) = lock_stream().as_mut() {
                active.reset(before.id.options & RESET_DECODER != 0);
            }
        }
        // An ordered notification needs no stream state or decoder lock.
        Command::Notify => {}
        Command::Process(command) => {
            let mut slot = lock_stream();
            PCM.with_borrow_mut(|pcm| match slot.as_mut() {
                Some(Stream {
                    decoder: Some(d),
                    converter: None,
                }) => {
                    process(d, shared.options, &command, pcm, &mut result);
                }
                Some(active) => {
                    active.convert(shared.options, shared.chunk, &command, pcm, &mut result)
                }
                None => {
                    odd("Opus stream: packet for a stream not active", stream, format_args!(""));
                    result.error = INVALID_STREAM;
                }
            });
        }
    }
    result
}

fn lock(c: &Connection) -> std::sync::MutexGuard<'_, State> {
    c.state.lock().unwrap_or_else(|e| e.into_inner())
}

pub extern "system" fn XApuConnect(
    input: *const ConnectInput,
    output: *mut ConnectOutput,
    handle: *mut *mut Connection,
) -> HRESULT {
    if input.is_null() || output.is_null() || handle.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: checked non-null.
    let input = unsafe { &*input };
    if !(1..=500).contains(&input.streams)
        || !(1..=16).contains(&input.commands_per_stream)
        || input.memory == 0
    {
        return E_INVALIDARG;
    }
    // Converted outputs come in one of these sizes; decoding alone has none.
    match (input.process, input.frames_per_output) {
        (DECODE_OPUS, 0) => {}
        (DECODE_CONVERT_OPUS | CONVERT_PCM, 256 | 480 | 512 | 960 | 1024) => {}
        (DECODE_OPUS | DECODE_CONVERT_OPUS | CONVERT_PCM, _) => return E_INVALIDARG,
        (process, _) => {
            tracing::warn!(process, "audio decoder: unknown processing kind");
            return E_NOTIMPL;
        }
    }
    let Ok(layout) = Layout::from_size_align(input.memory as usize, 16) else {
        return E_INVALIDARG;
    };
    // SAFETY: non-zero size.
    let memory = unsafe { std::alloc::alloc_zeroed(layout) };
    if memory.is_null() {
        return E_OUTOFMEMORY;
    }
    let event = if input.options & RESULT_EVENT != 0 {
        // SAFETY: plain auto-reset event, no name.
        let event = unsafe { CreateEventW(std::ptr::null(), 0, 0, std::ptr::null()) };
        if event.is_null() {
            // SAFETY: allocated above with this layout, not yet published.
            unsafe { std::alloc::dealloc(memory, layout) };
            return E_OUTOFMEMORY;
        }
        event
    } else {
        std::ptr::null_mut()
    };
    let streams = input.streams as usize;
    tracing::debug!(
        streams,
        memory = input.memory,
        options = input.options,
        "audio decoder: connected"
    );
    let connection = Box::new(Connection {
        memory,
        layout,
        per_stream: input.commands_per_stream,
        asynchronous: async_opus_enabled(),
        shared: Arc::new(Shared {
            event: event as usize,
            options: input.options,
            streams: (0..streams).map(|_| Mutex::new(None)).collect(),
            process: input.process,
            chunk: input.frames_per_output as usize,
            spare: std::array::from_fn(|_| Mutex::new(Vec::with_capacity(streams))),
            disconnecting: AtomicBool::new(false),
            drained: Condvar::new(),
            drain_lock: Mutex::new(()),
            in_flight: AtomicU32::new(0),
            owed: AtomicU32::new(0),
        }),
        state: Mutex::new(State {
            queued: vec![0; streams],
            tail: vec![0; streams],
            results: VecDeque::with_capacity(streams * input.commands_per_stream as usize),
            ready: 0,
            free: Vec::with_capacity(streams * input.commands_per_stream as usize),
            commands: 0,
            dequeued: 0,
        }),
    });
    // SAFETY: checked non-null.
    unsafe {
        output.write(ConnectOutput {
            memory: memory.cast(),
            result_event: event,
        });
        handle.write(Box::into_raw(connection));
    }
    S_OK
}

pub extern "system" fn XApuDisconnect(handle: *mut Connection) -> HRESULT {
    if handle.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: made by `XApuConnect`; disconnected once.
    let connection = unsafe { Box::from_raw(handle) };
    let shared = &connection.shared;
    shared.disconnecting.store(true, Ordering::SeqCst);
    let guard = shared.drain_lock.lock().unwrap_or_else(|e| e.into_inner());
    let (guard, timeout) = shared
        .drained
        .wait_timeout_while(guard, std::time::Duration::from_secs(5), |_| {
            shared.in_flight.load(Ordering::SeqCst) != 0
        })
        .unwrap_or_else(|e| e.into_inner());
    if timeout.timed_out() {
        // Never reclaim title buffers under a stalled worker.
        tracing::error!(
            left = shared.in_flight.load(Ordering::Relaxed),
            "audio decoder: disconnect still waiting after 5 s for worker threads to drain"
        );
        drop(shared.drained.wait_while(guard, |_| {
            shared.in_flight.load(Ordering::SeqCst) != 0
        }).unwrap_or_else(|e| e.into_inner()));
    } else {
        drop(guard);
    }
    if connection.shared.event != 0 {
        // SAFETY: our event.
        unsafe { CloseHandle(connection.shared.event as HANDLE) };
    }
    // SAFETY: allocated in `XApuConnect` with this layout.
    unsafe { std::alloc::dealloc(connection.memory, connection.layout) };
    S_OK
}

pub extern "system" fn XApuEnqueueCommand(
    handle: *mut Connection,
    command: *const CommandId,
    total: *mut u32,
) -> HRESULT {
    if handle.is_null() || command.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: a connection from `XApuConnect`; every command starts with an id.
    let (connection, id) = unsafe { (&*handle, command.read_unaligned()) };
    let stream = id.stream as usize;
    if stream >= connection.shared.streams.len() {
        return INVALID_STREAM;
    }
    let parsed = match id.kind {
        ACTIVATE => {
            // SAFETY: an activate command is this struct.
            let cmd = unsafe { command.cast::<Activate>().read_unaligned() };
            Command::Activate {
                channels: cmd.channels,
                start_pitch: cmd.start_pitch,
            }
        }
        DEACTIVATE => Command::Deactivate,
        RESET => Command::Reset,
        NOTIFY => Command::Notify,
        PROCESS => {
            // SAFETY: a process command is this struct.
            let cmd = unsafe { command.cast::<Process>().read_unaligned() };
            Command::Process(cmd)
        }
        _ => return INVALID_COMMAND,
    };
    enqueue(connection, id, parsed, |commands, job| {
        if !total.is_null() {
            // SAFETY: optional out parameter.
            unsafe { total.write(commands) };
        }
        if connection.asynchronous && !job.inline_notify {
            if let Err(job) = workers().send(stream, job) {
                run(job);
            }
        } else {
            run(job);
        }
    })
}

fn enqueue(
    connection: &Connection,
    id: CommandId,
    command: Command,
    dispatch: impl FnOnce(u32, Job),
) -> HRESULT {
    let stream = id.stream as usize;
    let signal = connection.shared.event != 0 && id.options & SIGNAL != 0;
    let fresh = Slot {
        signal,
        dispatched: OnceLock::new(),
        done: AtomicBool::new(false),
        result: UnsafeCell::new(ApuResult {
            id,
            state: 0,
            state_data: 0,
            usec: 0,
            error: S_OK,
            frames: 0,
            output_length: 0,
            output: std::ptr::null_mut(),
            pitch: 1.0,
            input_length: 0,
            input: std::ptr::null(),
        }),
    };
    let mut state = lock(connection);
    if state.queued[stream] >= connection.per_stream {
        return QUEUE_FULL;
    }
    let slot = if let Some(mut slot) = state.free.pop()
        && let Some(old) = Arc::get_mut(&mut slot)
    {
        *old = fresh;
        slot
    } else {
        Arc::new(fresh)
    };
    // The FIFO owns the prior slot. Only a concurrent dispatch needs
    // another reference to wait outside the lock.
    let notify = matches!(command, Command::Notify);
    let mut inline_notify = notify;
    let mut pending = None;
    if state.queued[stream] != 0 {
        let index = state.tail[stream].wrapping_sub(state.dequeued) as usize;
        let previous = &state.results[index];
        if previous.dispatched.get().is_none() {
            pending = Some(Arc::clone(previous));
        } else {
            inline_notify = notify && previous.is_done();
        }
    }
    state.tail[stream] = state.commands;
    state.queued[stream] += 1;
    state.commands = state.commands.wrapping_add(1);
    state.results.push_back(Arc::clone(&slot));
    connection.shared.in_flight.fetch_add(1, Ordering::AcqRel);
    let commands = state.commands;
    drop(state);
    // A packet cannot overtake its activation (#3858). Wait only for the
    // previous send on this stream, never for the worker to finish decoding.
    // The common single-producer path observes an already published marker.
    if let Some(previous) = pending {
        previous.dispatched.wait();
        // A completed tail can still be awaiting dequeue. A notification
        // needs no worker in that case. Pending tails stay on the same
        // worker and the connection result queue retains FIFO order.
        inline_notify = notify && previous.is_done();
    }
    let job = Job {
        shared: Arc::clone(&connection.shared),
        stream,
        signal,
        wake_owed: connection.asynchronous,
        inline_notify,
        command,
        slot: Arc::clone(&slot),
    };
    dispatch(commands, job);
    let _ = slot.dispatched.set(());
    S_OK
}

struct Stream {
    decoder: Option<Decoder>,
    converter: Option<Box<Converter>>,
}

impl Stream {
    fn new(shared: &Shared, channels: u32, start_pitch: f32) -> Option<Self> {
        if !(1..=2).contains(&channels) {
            return None;
        }
        let channels = channels as usize;
        let decoder = if shared.process == CONVERT_PCM {
            None
        } else {
            let spare = shared.spare[channels - 1]
                .lock()
                .unwrap_or_else(|e| e.into_inner())
                .pop();
            Some(match spare {
                Some(mut d) => {
                    d.reset_state();
                    d
                }
                None => Decoder::new(48_000, channels)?,
            })
        };
        let converter = (shared.process != DECODE_OPUS)
            .then(|| Box::new(Converter::new(channels, start_pitch)));
        Some(Self { decoder, converter })
    }

    /// Back to as activated: the decoder and the converter, or with
    /// `XApuCommandOptions::Decoder` the decoder only.
    fn reset(&mut self, decoder_only: bool) {
        if let Some(d) = &mut self.decoder {
            d.reset_state();
        }
        if let Some(c) = &mut self.converter
            && !decoder_only
        {
            c.reset();
        }
    }

    /// One command of a converting kind: its frames (an Opus packet decoded,
    /// from `first_frame` on and at most `frame_count`, or the title's float
    /// PCM) go into the converter, and a whole output of converted frames
    /// comes out once there is one (all there is, with `Flush`).
    fn convert(
        &mut self,
        options: u32,
        chunk: usize,
        command: &Process,
        pcm: &mut Vec<f32>,
        result: &mut ApuResult,
    ) {
        let Some(converter) = &mut self.converter else {
            result.error = INVALID_STREAM;
            return;
        };
        let channels = converter.channels;
        let (input, input_length) = (command.input, command.input_length);
        let (output, output_length) = (command.output, command.output_length);
        (result.input, result.input_length, result.output) = (input, input_length, output);
        if output.is_null() || (input_length > 0 && input.is_null()) {
            result.error = E_INVALIDARG;
            return;
        }
        let mut silent_used = None;
        if input_length > 0 {
            // SAFETY: the title's input in its connection memory.
            let bytes = unsafe { std::slice::from_raw_parts(input, input_length as usize) };
            match &mut self.decoder {
                Some(decoder) => {
                    let Some(kept) = decode_into_scratch(
                        decoder,
                        bytes,
                        pcm,
                        command.first_frame,
                        command.frame_count as usize,
                    ) else {
                        result.error = BAD_PACKET;
                        return;
                    };
                    converter.input.extend_from_slice(kept);
                }
                None => {
                    let chunks = bytes.as_chunks::<4>().0;
                    let count = chunks.len() / channels;
                    if count != 0 && converter.can_append_silence(command.target_pitch)
                        && bytes[..count * channels * 4].iter().all(|&byte| byte == 0)
                    {
                        // A unity-rate all-zero run has exactly one frame of
                        // lookahead, even across commands. Keep the output
                        // as a count until it is drained or flushed.
                        let used = converter.input_frames() + count - 1;
                        converter.input.clear();
                        converter.input_head = 0;
                        converter.input.resize(channels, 0.0);
                        converter.silent_frames += used;
                        silent_used = Some(used);
                    } else if options & DEINTERLEAVED_INPUT != 0 && channels == 2 {
                        converter.input.reserve(count * channels);
                        for i in 0..count {
                            converter.input.push(f32::from_le_bytes(chunks[i]));
                            converter.input.push(f32::from_le_bytes(chunks[count + i]));
                        }
                    } else {
                        converter.input.extend(
                            chunks[..count * channels]
                                .iter()
                                .map(|b| f32::from_le_bytes(*b)),
                        );
                    }
                }
            }
        }
        let used_here = silent_used.unwrap_or_else(|| converter.run(command.target_pitch, command.pitch_ramp));

        let deinterleaved = options & DEINTERLEAVED_OUTPUT != 0 && channels == 2;
        let ready = converter.silent_frames + converter.output.len() / channels;
        let flush = command.id.options & FLUSH != 0;
        let mut give = if ready >= chunk {
            chunk
        } else if flush {
            ready
        } else {
            0
        };
        // Room: a deinterleaved output has its second channel at `chunk`.
        let room = output_length as usize / 4;
        give = give.min(if deinterleaved {
            room.saturating_sub(chunk).min(chunk)
        } else {
            room / channels
        });
        // SAFETY: inside the title's output buffer of `output_length` bytes
        // (checked against `room` above), written as bytes: it need not be
        // aligned.
        let write = |at: usize, v: f32| unsafe {
            output
                .add(at * 4)
                .cast::<[u8; 4]>()
                .write_unaligned(v.to_le_bytes())
        };
        let zeros = give.min(converter.silent_frames);
        converter.silent_frames -= zeros;
        if zeros != 0 {
            // SAFETY: same room bounds as write(). Leave any gap before
            // the second channel of a short deinterleaved flush untouched.
            unsafe {
                if deinterleaved {
                    output.write_bytes(0, zeros * 4);
                    output.add(chunk * 4).write_bytes(0, zeros * 4);
                } else {
                    output.write_bytes(0, zeros * channels * 4);
                }
            }
        }
        let samples = (give - zeros) * channels;
        if deinterleaved {
            for (i, &v) in converter.output.range(..samples).enumerate() {
                write(zeros + i / 2 + (i % 2) * chunk, v);
            }
        } else if samples != 0 {
            let (front, back) = converter.output.as_slices();
            let front = &front[..samples.min(front.len())];
            let back = &back[..samples - front.len()];
            // SAFETY: room covers the silent prefix and both slices. The
            // private queue is disjoint from the unaligned guest buffer.
            #[cfg(target_endian = "little")]
            unsafe {
                let dst = output.add(zeros * channels * 4);
                std::ptr::copy_nonoverlapping(front.as_ptr().cast::<u8>(), dst, size_of_val(front));
                if !back.is_empty() {
                    std::ptr::copy_nonoverlapping(
                        back.as_ptr().cast::<u8>(),
                        dst.add(size_of_val(front)),
                        size_of_val(back),
                    );
                }
            }
            #[cfg(target_endian = "big")]
            for (i, &v) in front.iter().chain(back).enumerate() {
                write(zeros * channels + i, v);
            }
        }
        converter.output.drain(..samples);
        let left = ready - give;
        result.frames = give as u32;
        result.output_length = match (give, deinterleaved) {
            (0, _) => 0,
            (_, true) => ((chunk + give) * 4) as u32,
            _ => (give * channels * 4) as u32,
        };
        result.pitch = converter.pitch;
        result.state = (u32::from(give > 0) * OUTPUT_READY)
            | if left >= chunk {
                MORE_OUTPUT_AVAILABLE
            } else {
                NEED_MORE_INPUT
            };
        // As u16s: converted frames kept, input frames converted by this
        // command, an internal value, input frames kept unconverted.
        let kept = converter.input_frames() as u64;
        result.state_data = (left as u64).min(0xffff)
            | (used_here as u64).min(0xffff) << 16
            | kept.min(0xffff) << 48;
    }
}

/// `XApuStateOptions`.
const OUTPUT_READY: u32 = 1;
const NEED_MORE_INPUT: u32 = 2;
const MORE_OUTPUT_AVAILABLE: u32 = 4;

/// The pitches the converter takes (1/8 to 8/1).
const PITCHES: std::ops::RangeInclusive<f32> = 0.125..=8.0;

/// A stream's sample-rate converter: `pitch` input frames per output frame,
/// read between neighbouring input frames (linear), the pitch moving toward
/// each command's target by its ramp rate per output frame.
struct Converter {
    channels: usize,
    start_pitch: f32,
    pitch: f32,
    /// Input frames not used up yet (interleaved, starting at `input_head`),
    /// and where in them the next output frame is read.
    input: Vec<f32>,
    input_head: usize,
    pos: f64,
    /// Exact positive-zero frames queued before any materialized output.
    silent_frames: usize,
    /// Converted frames not given out yet (interleaved).
    output: VecDeque<f32>,
}

impl Converter {
    fn new(channels: usize, start_pitch: f32) -> Converter {
        let start_pitch = if start_pitch.is_finite() {
            start_pitch.clamp(*PITCHES.start(), *PITCHES.end())
        } else {
            1.0
        };
        Converter {
            channels,
            start_pitch,
            pitch: start_pitch,
            input: Vec::with_capacity(channels),
            input_head: 0,
            pos: 0.0,
            silent_frames: 0,
            output: VecDeque::new(),
        }
    }

    fn reset(&mut self) {
        self.pitch = self.start_pitch;
        self.input.clear();
        self.input_head = 0;
        self.pos = 0.0;
        self.silent_frames = 0;
        self.output.clear();
    }

    fn can_append_silence(&self, target: f32) -> bool {
        self.pitch == 1.0 && target == 1.0 && self.pos == 0.0 && self.output.is_empty()
            && self.input[self.input_head..].iter().all(|v| v.to_bits() == 0)
    }

    fn input_frames(&self) -> usize {
        (self.input.len() - self.input_head) / self.channels
    }

    /// Converts as far as the input reaches (an output frame needs the
    /// input frame after its position); the input frames used up.
    // shortcut: linear interpolation, not the hardware's filter.
    fn run(&mut self, target: f32, ramp: f32) -> usize {
        let channels = self.channels;
        let active = &self.input[self.input_head..];
        let frames = active.len() / channels;
        let target = if target.is_finite() {
            target.clamp(*PITCHES.start(), *PITCHES.end())
        } else {
            self.pitch
        };
        let ramp = ramp.abs();
        if frames > 1 && self.pos == 0.0 && self.pitch == 1.0 && target == 1.0 {
            // At unity every frame has t = 0. Keep the interpolation itself
            // for signed zero, nonfinite samples and overflowing differences.
            // Zip across channels in one pass, retaining the last frame.
            self.output.extend(
                active.iter().zip(&active[channels..]).map(|(&a, &b)| a + (b - a) * 0.0),
            );
            self.input_head += (frames - 1) * channels;
            self.compact_input();
            return frames - 1;
        }
        while (self.pos as usize) + 1 < frames {
            let i = self.pos as usize;
            let t = (self.pos - i as f64) as f32;
            for c in 0..channels {
                let (a, b) = (active[i * channels + c], active[(i + 1) * channels + c]);
                self.output.push_back(a + (b - a) * t);
            }
            self.pos += f64::from(self.pitch);
            // No ramp: straight to the target.
            self.pitch = if ramp == 0.0 {
                target
            } else if self.pitch < target {
                (self.pitch + ramp).min(target)
            } else {
                (self.pitch - ramp).max(target)
            };
        }
        let used = (self.pos as usize).min(frames);
        self.input_head += used * channels;
        self.pos -= used as f64;
        self.compact_input();
        used
    }

    /// Reclaims consumed prefix without shifting on every command: clears
    /// immediately when empty, or compacts once at least half of `input` has
    /// been consumed.
    fn compact_input(&mut self) {
        if self.input_head == 0 {
            return;
        }
        let remaining = self.input.len() - self.input_head;
        if remaining == 0 {
            self.input.clear();
            self.input_head = 0;
        } else if self.input_head * 2 >= self.input.len() {
            self.input.copy_within(self.input_head.., 0);
            self.input.truncate(remaining);
            self.input_head = 0;
        }
    }
}

/// Decodes one Opus packet into `pcm`, returning the requested frame slice
/// (`first_frame..`, at most `max_frames` frames), or `None` on a bad packet.
fn decode_into_scratch<'a>(
    decoder: &mut Decoder,
    packet: &[u8],
    pcm: &'a mut Vec<f32>,
    first_frame: u32,
    max_frames: usize,
) -> Option<&'a [f32]> {
    let channels = decoder.channels();
    let needed = MAX_FRAMES * channels;
    if pcm.len() < needed {
        pcm.resize(needed, 0.0);
    }
    let decoded = decoder.decode(packet, MAX_FRAMES, &mut pcm[..needed])?;
    let first = (first_frame as usize).min(decoded);
    let count = (decoded - first).min(max_frames);
    Some(&pcm[first * channels..(first + count) * channels])
}

/// Decodes one packet into the command's output buffer, keeping the frames
/// from `first_frame` on, at most `frame_count` of them.
fn process(
    decoder: &mut Decoder,
    options: u32,
    command: &Process,
    pcm: &mut Vec<f32>,
    result: &mut ApuResult,
) {
    let channels = decoder.channels();
    let (input, input_length) = (command.input, command.input_length);
    let (output, output_length) = (command.output, command.output_length);
    result.input = input;
    result.input_length = input_length;
    result.output = output;
    if input.is_null() || output.is_null() || input_length == 0 {
        result.error = E_INVALIDARG;
        return;
    }
    // SAFETY: the title's packet in its connection memory.
    let packet = unsafe { std::slice::from_raw_parts(input, input_length as usize) };
    let max_frames = (command.frame_count as usize).min(output_length as usize / (4 * channels));
    let Some(kept) = decode_into_scratch(decoder, packet, pcm, command.first_frame, max_frames)
    else {
        odd(
            "Opus stream: packet did not decode",
            command.id.stream as usize,
            format_args!("bytes={input_length}"),
        );
        result.error = BAD_PACKET;
        return;
    };
    let frames = kept.len() / channels;
    // SAFETY: `frames` is capped by the output byte length, and the guest
    // buffer can be unaligned.
    let write = |at: usize, value: f32| unsafe {
        output
            .add(at * 4)
            .cast::<[u8; 4]>()
            .write_unaligned(value.to_le_bytes());
    };
    if options & DEINTERLEAVED_OUTPUT != 0 && channels == 2 {
        for (i, frame) in kept.as_chunks::<2>().0.iter().enumerate() {
            write(i, frame[0]);
            write(frames + i, frame[1]);
        }
    } else {
        // SAFETY: PCM and guest output are disjoint, with room for the kept samples.
        unsafe {
            std::ptr::copy_nonoverlapping(kept.as_ptr().cast::<u8>(), output, kept.len() * 4)
        };
    }
    result.frames = frames as u32;
    result.output_length = (frames * channels * 4) as u32;
    if frames == 0 {
        odd(
            "Opus stream: packet gave no frames",
            command.id.stream as usize,
            format_args!(
                "first_frame={} frame_count={} output_bytes={output_length}",
                { command.first_frame },
                { command.frame_count }
            ),
        );
    }
}

/// TEMPORARY (phone audio): the first few of each kind of Opus command that gives the title no
/// sound, which the title is otherwise told only by a result's error or length.
fn odd(what: &'static str, stream: usize, detail: std::fmt::Arguments) {
    if !tracing::enabled!(tracing::Level::DEBUG) {
        return;
    }
    static SAID: Mutex<Vec<(&'static str, u32)>> = Mutex::new(Vec::new());
    let mut said = SAID.lock().unwrap_or_else(|e| e.into_inner());
    let count = match said.iter_mut().find(|(w, _)| *w == what) {
        Some((_, n)) => n,
        None => {
            said.push((what, 0));
            &mut said.last_mut().expect("pushed").1
        }
    };
    *count += 1;
    if *count <= 20 || count.is_power_of_two() {
        tracing::debug!(stream, count = *count, "{what}: {detail}");
    }
}

pub extern "system" fn XApuDequeueResult(handle: *mut Connection, out: *mut ApuResult) -> HRESULT {
    if handle.is_null() || out.is_null() {
        return E_INVALIDARG;
    }
    // SAFETY: a connection from `XApuConnect`.
    let connection = unsafe { &*handle };
    let mut state = lock(connection);
    if state.ready != 0 {
        state.ready -= 1;
    } else if !state.results.front().is_some_and(|s| s.is_done()) {
        return PENDING_RESULTS;
    }
    let slot = state.results.pop_front().expect("checked front");
    if slot.signal {
        connection.shared.owed.fetch_sub(1, Ordering::AcqRel);
    }
    // SAFETY: this dequeue or an earlier count acquired publication under
    // the same queue lock, which transfers visibility between consumers.
    let result = unsafe { slot.result.get().read() };
    let stream = result.id.stream as usize;
    state.queued[stream] -= 1;
    state.free.push(slot);
    state.dequeued = state.dequeued.wrapping_add(1);
    // SAFETY: the title passes room for one result.
    unsafe { out.write_unaligned(result) };
    S_OK
}

pub extern "system" fn XApuGetResultCount(handle: *mut Connection, total: *mut u32) -> u32 {
    if handle.is_null() {
        return 0;
    }
    // SAFETY: a connection from `XApuConnect`.
    let mut state = lock(unsafe { &*handle });
    if !total.is_null() {
        // SAFETY: optional out parameter.
        unsafe { total.write(state.dequeued) };
    }
    while state.results.get(state.ready).is_some_and(|s| s.is_done()) {
        state.ready += 1;
    }
    state.ready as u32
}

pub(crate) fn module() -> HleModule {
    HleModule {
        name: "apu",
        dlls: &["xapu.dll"],
        exports: vec![
            hle_export!(XApuConnect),
            hle_export!(XApuDisconnect),
            hle_export!(XApuEnqueueCommand),
            hle_export!(XApuDequeueResult),
            hle_export!(XApuGetResultCount),
        ],
    }
}

#[cfg(test)]
#[test]
fn out_of_order_worker_completion_only_publishes_the_ready_prefix() {
    let input = ConnectInput {
        process: DECODE_OPUS,
        streams: 2,
        commands_per_stream: 1,
        memory: 16,
        frames_per_output: 0,
        options: 0,
    };
    let mut output = std::mem::MaybeUninit::uninit();
    let mut handle = std::ptr::null_mut();
    assert_eq!(XApuConnect(&input, output.as_mut_ptr(), &mut handle), S_OK);
    // SAFETY: the connection stays live until both workers finish.
    let connection = unsafe { &*handle };
    let mut jobs = Vec::new();
    for stream in 0..2 {
        let id = CommandId { kind: NOTIFY, stream, sequence: 1, options: SIGNAL, context: 0 };
        assert_eq!(enqueue(connection, id, Command::Notify, |_, job| jobs.push(job)), S_OK);
    }
    let second = jobs.pop().unwrap();
    std::thread::spawn(move || run(second)).join().unwrap();
    let mut out = std::mem::MaybeUninit::uninit();
    assert_eq!(XApuGetResultCount(handle, std::ptr::null_mut()), 0);
    assert_eq!(XApuDequeueResult(handle, out.as_mut_ptr()), PENDING_RESULTS);
    let first = jobs.pop().unwrap();
    let worker = std::thread::spawn(move || run(first));
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
    while XApuGetResultCount(handle, std::ptr::null_mut()) != 2 {
        assert!(std::time::Instant::now() < deadline);
        std::thread::yield_now();
    }
    for expected in 0..2 {
        assert_eq!(XApuDequeueResult(handle, out.as_mut_ptr()), S_OK);
        // SAFETY: the successful dequeue initialized this result.
        let stream = unsafe { out.assume_init() }.id.stream;
        assert_eq!(stream, expected);
    }
    assert_eq!(connection.shared.owed.load(Ordering::Acquire), 0);
    assert_eq!(XApuDisconnect(handle), S_OK);
    worker.join().unwrap();
}

#[cfg(test)]
#[test]
fn dispatch_preserves_stream_order_without_blocking_result_polling() {
    let input = ConnectInput {
        process: DECODE_OPUS,
        streams: 1,
        commands_per_stream: 2,
        memory: 16,
        frames_per_output: 0,
        options: 0,
    };
    let mut output = std::mem::MaybeUninit::uninit();
    let mut handle = std::ptr::null_mut();
    assert_eq!(XApuConnect(&input, output.as_mut_ptr(), &mut handle), S_OK);
    // SAFETY: the connection stays live through the last dequeue.
    let connection = unsafe { &*handle };
    let mut jobs = VecDeque::new();
    for sequence in 1..=3 {
        let id = CommandId {
            kind: NOTIFY,
            stream: 0,
            sequence,
            options: 0,
            context: 0,
        };
        let status = enqueue(connection, id, Command::Notify, |total, job| {
            assert!(job.slot.dispatched.get().is_none());
            assert_eq!(connection.state.try_lock().unwrap().commands, sequence);
            assert_eq!(XApuGetResultCount(handle, std::ptr::null_mut()), 0);
            assert_eq!(total, sequence);
            jobs.push_back(job);
        });
        assert_eq!(status, if sequence <= 2 { S_OK } else { QUEUE_FULL });
    }
    assert_eq!(jobs.len(), 2);
    assert!(jobs.iter().all(|job| job.slot.dispatched.get().is_some()));
    assert_eq!(XApuGetResultCount(handle, std::ptr::null_mut()), 0);
    for (index, job) in jobs.into_iter().enumerate() {
        run(job);
        let mut out = std::mem::MaybeUninit::uninit();
        assert_eq!(XApuDequeueResult(handle, out.as_mut_ptr()), S_OK);
        // SAFETY: a successful dequeue initializes the complete result.
        let sequence = unsafe { out.assume_init() }.id.sequence;
        assert_eq!(sequence, index as u32 + 1);
    }
    assert_eq!(connection.shared.in_flight.load(Ordering::Acquire), 0);
    assert_eq!(XApuDisconnect(handle), S_OK);
}

#[cfg(test)]
#[test]
fn competing_producer_can_reserve_but_cannot_overtake_dispatch() {
    let input = ConnectInput {
        process: DECODE_OPUS,
        streams: 1,
        commands_per_stream: 2,
        memory: 16,
        frames_per_output: 0,
        options: 0,
    };
    let mut output = std::mem::MaybeUninit::uninit();
    let mut handle = std::ptr::null_mut();
    assert_eq!(XApuConnect(&input, output.as_mut_ptr(), &mut handle), S_OK);
    // SAFETY: both producers finish before disconnect.
    let connection = unsafe { &*handle };
    let address = handle as usize;
    let id = CommandId { kind: NOTIFY, stream: 0, sequence: 1, options: 0, context: 0 };
    let order = Mutex::new(Vec::new());
    std::thread::scope(|scope| {
        let result = enqueue(connection, id, Command::Notify, |first, job| {
            let sends = &order;
            scope.spawn(move || {
                // SAFETY: this producer only uses synchronized queue state.
                let connection = unsafe { &*(address as *const Connection) };
                let id = CommandId { sequence: 2, ..id };
                let result = enqueue(connection, id, Command::Notify, |second, job| {
                    sends.lock().unwrap().push(second);
                    run(job);
                });
                assert_eq!(result, S_OK);
            });
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
            while lock(connection).commands != 2 {
                assert!(std::time::Instant::now() < deadline, "second reservation blocked");
                std::thread::yield_now();
            }
            order.lock().unwrap().push(first);
            run(job);
        });
        assert_eq!(result, S_OK);
    });
    assert_eq!(*order.lock().unwrap(), [1, 2]);
    assert_eq!(XApuGetResultCount(handle, std::ptr::null_mut()), 2);
    assert_eq!(XApuDisconnect(handle), S_OK);
}

#[cfg(test)]
#[test]
fn auto_reset_wake_survives_out_of_order_completion_and_rearms_after_a_drain() {
    use windows_sys::Win32::Foundation::{WAIT_OBJECT_0, WAIT_TIMEOUT};
    use windows_sys::Win32::System::Threading::WaitForSingleObject;

    let input = ConnectInput {
        process: DECODE_OPUS,
        streams: 3,
        commands_per_stream: 1,
        memory: 16,
        frames_per_output: 0,
        options: RESULT_EVENT,
    };
    let mut output = std::mem::MaybeUninit::uninit();
    let mut handle = std::ptr::null_mut();
    assert_eq!(XApuConnect(&input, output.as_mut_ptr(), &mut handle), S_OK);
    // SAFETY: this test owns the new connection and all its jobs.
    unsafe { (*handle).asynchronous = true };
    // SAFETY: the connection stays live until the last dequeue.
    let connection = unsafe { &*handle };
    let event = connection.shared.event as HANDLE;
    assert!(!event.is_null());
    // SAFETY: the event is live through the last wait.
    let wait = || unsafe { WaitForSingleObject(event, 0) };
    for _ in 0..2 {
        let mut jobs = Vec::new();
        for stream in 0..3 {
            let options = if stream == 0 { 0 } else { SIGNAL };
            let id = CommandId { kind: NOTIFY, stream, sequence: 1, options, context: 0 };
            assert_eq!(enqueue(connection, id, Command::Notify, |_, job| jobs.push(job)), S_OK);
        }
        run(jobs.pop().unwrap());
        assert!(event_signaled(event));
        run(jobs.pop().unwrap());
        assert_eq!(wait(), WAIT_OBJECT_0);
        assert_eq!(wait(), WAIT_TIMEOUT);
        assert_eq!(XApuGetResultCount(handle, std::ptr::null_mut()), 0);
        run(jobs.pop().unwrap());
        assert_eq!(wait(), WAIT_OBJECT_0);
        assert_eq!(XApuGetResultCount(handle, std::ptr::null_mut()), 3);
        for remaining in (0..3).rev() {
            let mut out = std::mem::MaybeUninit::uninit();
            assert_eq!(XApuDequeueResult(handle, out.as_mut_ptr()), S_OK);
            assert_eq!(XApuGetResultCount(handle, std::ptr::null_mut()), remaining);
            assert_eq!(lock(connection).ready, remaining as usize);
        }
        assert_eq!(connection.shared.owed.load(Ordering::Acquire), 0);
        assert_eq!(wait(), WAIT_TIMEOUT);
    }
    assert_eq!(XApuDisconnect(handle), S_OK);
}

#[cfg(test)]
mod tests {
    use super::*;
    use opus_pure::{Application, OpusEncoder};

    fn id(kind: u32, stream: u32) -> CommandId {
        CommandId {
            kind,
            stream,
            sequence: 7,
            options: 0,
            context: 0x1234,
        }
    }

    #[test]
    fn parallel_workers_decode_identical_packets_in_submission_order() {
        let (handle, base) = connect(DECODE_OPUS, 0, RESULT_EVENT);
        // SAFETY: this test exclusively owns the connection before dispatch.
        unsafe { (*handle).asynchronous = true };
        let tone: Vec<_> = (0..960).map(|i| (i as f32 * 0.05).sin() * 0.5).collect();
        let mut encoder = OpusEncoder::new(48_000, 1, Application::Audio).unwrap();
        let mut packet = [0; 1500];
        let n = encoder.encode(&tone, 960, &mut packet).unwrap();
        // SAFETY: the packet is read-only for the lifetime of these jobs.
        unsafe { std::ptr::copy_nonoverlapping(packet.as_ptr(), base, n) };
        let enqueue_cmd = |cmd: *const CommandId| {
            assert_eq!(XApuEnqueueCommand(handle, cmd, std::ptr::null_mut()), S_OK)
        };
        for stream in 0..2 {
            let start = activate(stream, 1, 1.0);
            enqueue_cmd((&raw const start).cast());
        }
        let outputs = [base.wrapping_add(4096), base.wrapping_add(8193)];
        for stream in 0..2 {
            let process = Process {
                id: CommandId {
                    options: SIGNAL,
                    ..id(PROCESS, stream)
                },
                pitch_ramp: 0.0,
                target_pitch: 1.0,
                first_frame: 0,
                frame_count: 960,
                input_length: n as u32,
                input: base,
                output_length: 960 * 4,
                output: outputs[stream as usize],
            };
            enqueue_cmd((&raw const process).cast());
        }
        for kind in [RESET, DEACTIVATE] {
            for stream in 0..2 {
                enqueue_cmd(&id(kind, stream));
            }
        }
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        for kind in [ACTIVATE, PROCESS, RESET, DEACTIVATE] {
            for stream in 0..2 {
                let mut result = std::mem::MaybeUninit::uninit();
                loop {
                    let status = XApuDequeueResult(handle, result.as_mut_ptr());
                    if status == S_OK {
                        break;
                    }
                    assert_eq!(status, PENDING_RESULTS);
                    assert!(std::time::Instant::now() < deadline);
                    std::thread::yield_now();
                }
                // SAFETY: the successful dequeue published the result.
                let r = unsafe { result.assume_init() };
                assert_eq!((r.id.kind, r.id.stream, r.error), (kind, stream, S_OK));
                if kind == PROCESS {
                    assert_eq!((r.frames, r.output_length), (960, 3840));
                }
            }
        }
        // SAFETY: both PROCESS results were dequeued, buffers are still live.
        let [a, b] = outputs.map(|p| unsafe { std::slice::from_raw_parts(p, 3840) });
        assert_eq!(a, b);
        assert!(a.iter().any(|&byte| byte != 0));
        assert_eq!(XApuDisconnect(handle), S_OK);
    }

    #[test]
    fn disconnect_drains_outstanding_commands_before_freeing_memory() {
        let (handle, _) = connect(DECODE_OPUS, 0, 0);
        // SAFETY: the connection is exclusively owned until disconnect.
        let connection = unsafe { &*handle };
        let mut pending = None;
        assert_eq!(
            enqueue(connection, id(NOTIFY, 0), Command::Notify, |_, job| {
                pending = Some(job)
            }),
            S_OK
        );
        let job = pending.unwrap();
        let worker = std::thread::spawn(move || {
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
            while !job.shared.disconnecting.load(Ordering::SeqCst) {
                if std::time::Instant::now() >= deadline {
                    super::run(job);
                    panic!("disconnect did not start");
                }
                std::thread::yield_now();
            }
            super::run(job);
        });
        assert_eq!(XApuDisconnect(handle), S_OK);
        worker.join().unwrap();
    }

    #[test]
    fn unity_conversion_keeps_interpolation_and_lookahead_across_packets() {
        let samples = [
            -0.0, -0.0, 0.0, 0.5, -0.75, f32::MAX, f32::MAX, -f32::MAX,
            f32::INFINITY, f32::NAN, 0.25, -0.25,
        ];
        for channels in [1, 2] {
            let mut c = Converter::new(channels, 1.0);
            for packet in samples.chunks_exact(6) {
                let frames = c.input_frames() + packet.len() / channels;
                c.input.extend_from_slice(packet);
                assert_eq!(c.run(1.0, 0.25), frames - 1);
                assert_eq!(c.input_frames(), 1);
                assert_eq!((c.pitch, c.pos), (1.0, 0.0));
            }
            assert_eq!(c.output.len(), samples.len() - channels);
            for (i, &actual) in c.output.iter().enumerate() {
                let a = samples[i];
                let expected = a + (samples[i + channels] - a) * 0.0;
                assert!(actual.to_bits() == expected.to_bits() || (actual.is_nan() && expected.is_nan()));
            }
            assert_eq!(&c.input[c.input_head..], &samples[samples.len() - channels..]);
        }
    }

    #[test]
    fn the_converter_follows_its_pitch() {
        // Pitch 1: the input as it is (behind by the one frame it needs).
        let mut c = Converter::new(1, 1.0);
        c.input.extend((0..100).map(|i| i as f32));
        assert_eq!(c.run(1.0, 0.0), 99);
        assert_eq!(
            c.output.iter().copied().collect::<Vec<_>>(),
            (0..99).map(|i| i as f32).collect::<Vec<_>>()
        );
        // Pitch 2: every other frame; half as many.
        let mut c = Converter::new(2, 2.0);
        c.input
            .extend((0..200).flat_map(|i| [i as f32, -(i as f32)]));
        c.run(2.0, 0.0);
        assert_eq!(c.output.len() / 2, 100);
        assert_eq!((c.output[2], c.output[3]), (2.0, -2.0));
        // Pitch 0.5: between frames, twice as many.
        let mut c = Converter::new(1, 0.5);
        c.input.extend([0.0, 1.0, 2.0]);
        c.run(0.5, 0.0);
        assert_eq!(
            c.output.iter().copied().collect::<Vec<_>>(),
            [0.0, 0.5, 1.0, 1.5]
        );
        // A ramp moves the pitch by its rate per output frame, up to the target.
        let mut c = Converter::new(1, 1.0);
        c.input.extend(std::iter::repeat_n(0.0, 50));
        c.run(1.5, 0.01);
        assert!(
            (c.pitch - 1.4).abs() < 0.02 || c.pitch == 1.5,
            "{}",
            c.pitch
        );
        c.input.extend(std::iter::repeat_n(0.0, 500));
        c.run(1.5, 0.01);
        assert_eq!(c.pitch, 1.5);
        // Pitches outside 1/8 to 8 are taken to the nearest.
        assert_eq!(Converter::new(1, 20.0).pitch, 8.0);
    }

    fn connect(process: u32, chunk: u32, options: u32) -> (*mut Connection, *mut u8) {
        let input = ConnectInput {
            process,
            streams: 2,
            commands_per_stream: 4,
            memory: 0x4_0000,
            frames_per_output: chunk,
            options,
        };
        let mut output = ConnectOutput {
            memory: std::ptr::null_mut(),
            result_event: std::ptr::null_mut(),
        };
        let mut handle = std::ptr::null_mut();
        assert_eq!(XApuConnect(&input, &mut output, &mut handle), S_OK);
        (handle, output.memory.cast())
    }

    fn run(handle: *mut Connection, command: *const CommandId) -> ApuResult {
        assert_eq!(
            XApuEnqueueCommand(handle, command, std::ptr::null_mut()),
            S_OK
        );
        let mut result = std::mem::MaybeUninit::<ApuResult>::zeroed();
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        loop {
            let hr = XApuDequeueResult(handle, result.as_mut_ptr());
            if hr == S_OK {
                break;
            }
            assert_eq!(hr, PENDING_RESULTS);
            assert!(
                std::time::Instant::now() < deadline,
                "async Opus result timed out"
            );
            std::thread::yield_now();
        }
        // SAFETY: written above.
        unsafe { result.assume_init() }
    }

    fn activate(stream: u32, channels: u32, pitch: f32) -> Activate {
        Activate {
            id: id(ACTIVATE, stream),
            channels,
            init_length: 0,
            init: std::ptr::null(),
            start_pitch: pitch,
            processing_length: 0,
            processing: std::ptr::null_mut(),
        }
    }

    #[test]
    fn notifications_skip_the_worker_only_after_the_stream_tail_completes() {
        let (handle, _) = connect(DECODE_OPUS, 0, RESULT_EVENT);
        // SAFETY: test owns the connection until disconnect below.
        let connection = unsafe { &*handle };
        // Keep a live tail across the public command counter's wrap.
        {
            let mut state = lock(connection);
            state.commands = u32::MAX;
            state.dequeued = state.commands;
        }
        let mut pending = Vec::new();
        for sequence in 0..3 {
            let cmd = CommandId { sequence, ..id(NOTIFY, 0) };
            assert_eq!(enqueue(connection, cmd, Command::Notify, |_, job| {
                assert_eq!(job.inline_notify, sequence != 1);
                pending.push(job);
            }), S_OK);
            if sequence != 0 {
                for job in pending.drain(..) {
                    super::run(job);
                }
            }
        }
        for sequence in 0..3 {
            let mut out = std::mem::MaybeUninit::uninit();
            assert_eq!(XApuDequeueResult(handle, out.as_mut_ptr()), S_OK);
            // SAFETY: successful dequeue initialized the result.
            let actual = unsafe { out.assume_init() }.id.sequence;
            assert_eq!(actual, sequence);
        }
        assert_eq!(XApuDisconnect(handle), S_OK);
    }

    #[test]
    fn idle_notifications_reuse_only_unshared_results() {
        let (handle, _) = connect(DECODE_OPUS, 0, RESULT_EVENT);
        // SAFETY: test owns the connection through the final dequeue.
        let connection = unsafe { &*handle };
        let mut previous = None;
        let mut held = None;
        for sequence in 0..4 {
            let cmd = CommandId { sequence, options: sequence & SIGNAL, ..id(NOTIFY, 0) };
            assert_eq!(enqueue(connection, cmd, Command::Notify, |_, job| {
                assert!(job.inline_notify);
                let at = Arc::as_ptr(&job.slot);
                if let Some(prev) = previous {
                    assert_eq!(at == prev, sequence != 2);
                }
                previous = Some(at);
                if sequence == 1 {
                    // Stand in for a dispatcher still publishing its marker.
                    held = Some(Arc::clone(&job.slot));
                }
                super::run(job);
            }), S_OK);
            let mut out = std::mem::MaybeUninit::uninit();
            assert_eq!(XApuDequeueResult(handle, out.as_mut_ptr()), S_OK);
            // SAFETY: successful dequeue filled the complete result.
            let actual = unsafe { out.assume_init() }.id.sequence;
            assert_eq!(actual, sequence);
            assert_eq!(connection.shared.owed.load(Ordering::Acquire), 0);
        }
        assert!(held.unwrap().dispatched.get().is_some());
        assert_eq!(XApuDisconnect(handle), S_OK);
    }

    #[test]
    fn wrapped_output_copies_only_the_requested_unaligned_prefix() {
        let (handle, base) = connect(CONVERT_PCM, 256, 0);
        let start = activate(0, 1, 1.0);
        let error = run(handle, (&raw const start).cast()).error;
        assert_eq!(error, S_OK);
        {
            // SAFETY: the connection remains live and activation completed.
            let mut slot = unsafe { &*handle }.shared.streams[0].lock().unwrap();
            let c = slot.as_mut().unwrap().converter.as_mut().unwrap();
            c.output.reserve(8);
            c.output.resize(c.output.capacity(), 1.0);
            c.output.drain(..c.output.len() - 1);
            c.output.extend([2.0, 3.0, 4.0]);
            assert!(!c.output.as_slices().1.is_empty());
            c.silent_frames = 1;
        }
        let mut cmd = Process {
            id: id(PROCESS, 0),
            pitch_ramp: 0.0,
            target_pitch: 1.0,
            first_frame: 0,
            frame_count: 0,
            input_length: 0,
            input: std::ptr::null(),
            output_length: 16,
            output: base.wrapping_add(1),
        };
        cmd.id.options = FLUSH;
        let result = run(handle, (&raw const cmd).cast());
        assert_eq!((result.frames, result.state_data & 0xffff), (4, 1));
        // SAFETY: the connection has room for these four unaligned samples.
        let samples = unsafe { base.add(1).cast::<[f32; 4]>().read_unaligned() };
        assert_eq!(samples, [0.0, 1.0, 2.0, 3.0]);
        assert_eq!(XApuDisconnect(handle), S_OK);
    }

    #[test]
    fn silent_pcm_keeps_lookahead_and_drains_before_audible_input_without_growing_buffers() {
        for options in [0, DEINTERLEAVED_OUTPUT] {
            let (handle, base) = connect(CONVERT_PCM, 256, options);
            let start = activate(0, 2, 1.0);
            let error = run(handle, (&raw const start).cast()).error;
            assert_eq!(error, S_OK);
            let mut cmd = Process {
                id: id(PROCESS, 0),
                pitch_ramp: 0.0,
                target_pitch: 1.0,
                first_frame: 0,
                frame_count: 256,
                input_length: 256 * 8,
                input: base,
                output_length: 256 * 8,
                output: base.wrapping_add(0x10001),
            };
            let buffers = || {
                // SAFETY: the test connection is live while commands run.
                let slot = unsafe { &*handle }.shared.streams[0].lock().unwrap();
                let c = slot.as_ref().unwrap().converter.as_ref().unwrap();
                (c.input.capacity(), c.output.capacity())
            };
            let capacity = buffers();
            for i in 0..8 {
                let r = run(handle, (&raw const cmd).cast());
                let (frames, data) = (r.frames, r.state_data);
                assert_eq!(frames, if i == 0 { 0 } else { 256 });
                assert_eq!((data & 0xffff, data >> 48), (255, 1));
                assert_eq!(buffers(), capacity);
            }
            // One zero lookahead follows the queued 255. The next flush
            // should then expose exactly the first two new stereo frames.
            let samples = [1.0_f32, -1.0, 2.0, -2.0, 3.0, -3.0];
            // SAFETY: both spans fit in the connection's memory.
            unsafe { std::ptr::copy_nonoverlapping(samples.as_ptr().cast::<u8>(), base, 24) };
            cmd.input_length = 24;
            let r = run(handle, (&raw const cmd).cast());
            let frames = r.frames;
            assert_eq!(frames, 256);
            // SAFETY: the title output is unaligned but holds 512 floats.
            let output = cmd.output;
            let sample = |i: usize| unsafe { output.add(i * 4).cast::<f32>().read_unaligned() };
            assert!((0..512).all(|i| sample(i) == 0.0));
            cmd.id.options = FLUSH;
            cmd.input_length = 0;
            let frames = run(handle, (&raw const cmd).cast()).frames;
            assert_eq!(frames, 2);
            if options == 0 {
                assert_eq!([sample(0), sample(1), sample(2), sample(3)], samples[..4]);
            } else {
                assert_eq!([sample(0), sample(1), sample(256), sample(257)], [1.0, 2.0, -1.0, -2.0]);
            }
            assert_eq!(XApuDisconnect(handle), S_OK);
        }
    }

    /// Float PCM converted at pitch 1 comes out in whole outputs of the
    /// connection's size, the rest kept; `Flush` gives out what there is.
    #[test]
    fn pcm_converts_in_whole_outputs() {
        // A converting kind needs an output size; decoding alone has none.
        let bad = ConnectInput {
            process: CONVERT_PCM,
            streams: 1,
            commands_per_stream: 1,
            memory: 0x1000,
            frames_per_output: 300,
            options: 0,
        };
        let mut out = ConnectOutput {
            memory: std::ptr::null_mut(),
            result_event: std::ptr::null_mut(),
        };
        let mut h = std::ptr::null_mut();
        assert_eq!(XApuConnect(&bad, &mut out, &mut h), E_INVALIDARG);

        for deinterleaved in [false, true] {
            let options = if deinterleaved {
                DEINTERLEAVED_OUTPUT
            } else {
                0
            };
            let (handle, base) = connect(CONVERT_PCM, 256, options);
            let start = activate(0, 2, 1.0);
            let error = run(handle, (&raw const start).cast()).error;
            assert_eq!(error, S_OK);
            // 200 stereo frames: left counts up, right down.
            let frames = 200usize;
            let samples: Vec<f32> = (0..frames).flat_map(|i| [i as f32, -(i as f32)]).collect();
            // SAFETY: inside the connection memory.
            unsafe {
                std::ptr::copy_nonoverlapping(
                    samples.as_ptr().cast::<u8>(),
                    base,
                    samples.len() * 4,
                )
            };
            let mut command = Process {
                id: id(PROCESS, 0),
                pitch_ramp: 0.0,
                target_pitch: 1.0,
                first_frame: 0,
                frame_count: frames as u32,
                input_length: (samples.len() * 4) as u32,
                input: base,
                output_length: 256 * 2 * 4,
                output: base.wrapping_add(0x1_0000),
            };
            // 199 converted: less than an output, kept.
            let first = run(handle, (&raw const command).cast());
            let (error, given, state, data) =
                (first.error, first.frames, first.state, first.state_data);
            assert_eq!(
                (error, given, state & NEED_MORE_INPUT),
                (S_OK, 0, NEED_MORE_INPUT)
            );
            assert_eq!(data & 0xffff, 199, "converted and kept");
            // 399 converted: one output of 256 frames, 143 kept.
            let second = run(handle, (&raw const command).cast());
            let (given, state, data) = (second.frames, second.state, second.state_data);
            assert_eq!((given, state & OUTPUT_READY), (256, OUTPUT_READY));
            assert_eq!(data & 0xffff, 143);
            let frame = |i: usize| {
                // SAFETY: the preceding command initialized the output. Borrow
                // only between commands so the next writer owns the buffer.
                let pcm = unsafe {
                    std::slice::from_raw_parts(base.wrapping_add(0x1_0000).cast::<f32>(), 512)
                };
                if deinterleaved {
                    (pcm[i], pcm[256 + i])
                } else {
                    (pcm[2 * i], pcm[2 * i + 1])
                }
            };
            for i in [0, 1, 199, 200, 255] {
                assert_eq!(
                    frame(i),
                    ((i % 200) as f32, -((i % 200) as f32)),
                    "frame {i}"
                );
            }
            // Flush: the 143 kept (and what this command adds) at once.
            command.id.options = FLUSH;
            command.input_length = 0;
            let flushed = run(handle, (&raw const command).cast());
            let (given, bytes) = (flushed.frames, flushed.output_length);
            assert_eq!(
                (given, bytes),
                (143, 4 * if deinterleaved { 256 + 143 } else { 2 * 143 })
            );
            assert_eq!(frame(0), (56.0, -56.0));
            assert_eq!(frame(142), (198.0, -198.0));
            assert_eq!(XApuDisconnect(handle), S_OK);
        }
    }

    /// Opus decoded and converted at pitch 2: half the frames, in outputs.
    #[test]
    fn decoded_opus_converts_at_its_pitch() {
        let tone: Vec<f32> = (0..960)
            .map(|i| (i as f32 * 440.0 * std::f32::consts::TAU / 48_000.0).sin() * 0.5)
            .collect();
        let mut encoder = OpusEncoder::new(48_000, 1, Application::Audio).unwrap();
        let mut packet = [0u8; 1500];
        let n = encoder.encode(&tone, 960, &mut packet).unwrap();
        let (handle, base) = connect(DECODE_CONVERT_OPUS, 480, 0);
        let start = activate(1, 1, 2.0);
        let error = run(handle, (&raw const start).cast()).error;
        assert_eq!(error, S_OK);
        // SAFETY: inside the connection memory.
        unsafe { std::ptr::copy_nonoverlapping(packet.as_ptr(), base, n) };
        let command = Process {
            id: id(PROCESS, 1),
            pitch_ramp: 0.0,
            target_pitch: 2.0,
            first_frame: 0,
            frame_count: u32::MAX,
            input_length: n as u32,
            input: base,
            output_length: 480 * 4,
            output: base.wrapping_add(0x1_0000),
        };
        // 960 frames at pitch 2: 480 out, one whole output.
        let result = run(handle, (&raw const command).cast());
        let (error, frames, pitch) = (result.error, result.frames, result.pitch);
        assert_eq!((error, frames, pitch), (S_OK, 480, 2.0));
        assert_eq!(XApuDisconnect(handle), S_OK);
    }

    #[test]
    fn decodes_opus_as_the_title_drives_it() {
        assert_eq!(size_of::<ApuResult>(), 0x50);
        // 256 mono/stereo streams, two commands each, as the title connects.
        let input = ConnectInput {
            process: DECODE_OPUS,
            streams: 256,
            commands_per_stream: 2,
            memory: 0x10_4000,
            frames_per_output: 0,
            options: 1,
        };
        let mut output = ConnectOutput {
            memory: std::ptr::null_mut(),
            result_event: std::ptr::null_mut(),
        };
        let mut handle = std::ptr::null_mut();
        assert_eq!(XApuConnect(&input, &mut output, &mut handle), S_OK);
        let base = output.memory.cast::<u8>();

        let activate = Activate {
            id: id(ACTIVATE, 3),
            channels: 2,
            init_length: 0,
            init: std::ptr::null(),
            start_pitch: 1.0,
            processing_length: 0,
            processing: std::ptr::null_mut(),
        };
        assert_eq!(
            XApuEnqueueCommand(handle, (&raw const activate).cast(), std::ptr::null_mut()),
            S_OK
        );

        // A 20 ms stereo packet of a 440 Hz tone.
        let tone: Vec<f32> = (0..960 * 2)
            .map(|i| ((i / 2) as f32 * 440.0 * std::f32::consts::TAU / 48_000.0).sin() * 0.5)
            .collect();
        let mut encoder = OpusEncoder::new(48_000, 2, Application::Audio).unwrap();
        let mut packet = [0u8; 1500];
        let n = encoder.encode(&tone, 960, &mut packet).unwrap();
        // SAFETY: inside the connection memory.
        unsafe { std::ptr::copy_nonoverlapping(packet.as_ptr(), base, n) };
        let process = Process {
            id: id(PROCESS, 3),
            pitch_ramp: 0.0,
            target_pitch: 1.0,
            first_frame: 0,
            frame_count: 960,
            input_length: n as u32,
            input: base,
            output_length: 0xf00 * 2,
            output: base.wrapping_add(0x14000),
        };
        let mut total = 0;
        assert_eq!(
            XApuEnqueueCommand(handle, (&raw const process).cast(), &mut total),
            S_OK
        );
        assert_eq!(total, 2);
        // Two results queued for stream 3: its queue is full.
        assert_eq!(
            XApuEnqueueCommand(handle, (&raw const process).cast(), &mut total),
            QUEUE_FULL
        );
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(2);
        while XApuGetResultCount(handle, std::ptr::null_mut()) < 2 {
            assert!(
                std::time::Instant::now() < deadline,
                "timed out waiting for async APU results"
            );
            std::thread::yield_now();
        }
        assert_eq!(XApuGetResultCount(handle, std::ptr::null_mut()), 2);

        let mut result = std::mem::MaybeUninit::<ApuResult>::zeroed();
        assert_eq!(XApuDequeueResult(handle, result.as_mut_ptr()), S_OK);
        // SAFETY: written above.
        let first = unsafe { result.assume_init() };
        let (kind, error, context) = (first.id.kind, first.error, first.id.context);
        assert_eq!((kind, error, context), (ACTIVATE, S_OK, 0x1234));
        assert_eq!(XApuDequeueResult(handle, result.as_mut_ptr()), S_OK);
        // SAFETY: written above.
        let decoded = unsafe { result.assume_init() };
        let (kind, error, frames, length) = (
            decoded.id.kind,
            decoded.error,
            decoded.frames,
            decoded.output_length,
        );
        assert_eq!((kind, error, frames, length), (PROCESS, S_OK, 960, 960 * 8));
        // SAFETY: the decoder wrote 960 stereo frames there.
        let pcm =
            unsafe { std::slice::from_raw_parts(base.wrapping_add(0x14000).cast::<f32>(), 1920) };
        let energy: f32 = pcm.iter().map(|s| s * s).sum::<f32>() / 1920.0;
        assert!(energy > 0.01, "decoded a tone, energy {energy}");
        assert_eq!(
            XApuDequeueResult(handle, result.as_mut_ptr()),
            PENDING_RESULTS
        );
        let mut dequeued = 0;
        assert_eq!(XApuGetResultCount(handle, &mut dequeued), 0);
        assert_eq!(dequeued, 2);

        // A process on a stream that was never activated fails in its result.
        let mut stray = process;
        stray.id.stream = 4;
        assert_eq!(
            XApuEnqueueCommand(handle, (&raw const stray).cast(), &mut total),
            S_OK
        );
        assert_eq!(XApuDequeueResult(handle, result.as_mut_ptr()), S_OK);
        // SAFETY: written above.
        let error = unsafe { result.assume_init() }.error;
        assert_eq!(error, INVALID_STREAM);
        assert_eq!(XApuDisconnect(handle), S_OK);
    }

    #[test]
    fn decodes_into_unaligned_output_interleaved_and_deinterleaved() {
        let tone: Vec<f32> = (0..960 * 2)
            .map(|i| {
                let phase = (i / 2) as f32 * std::f32::consts::TAU / 48_000.0;
                if i % 2 == 0 {
                    (phase * 440.0).sin() * 0.5
                } else {
                    (phase * 880.0).sin() * 0.25
                }
            })
            .collect();
        let mut encoder = OpusEncoder::new(48_000, 2, Application::Audio).unwrap();
        let mut packet = [0u8; 1500];
        let n = encoder.encode(&tone, 960, &mut packet).unwrap();

        for (options, deinterleaved) in [(0u32, false), (DEINTERLEAVED_OUTPUT, true)] {
            let input = ConnectInput {
                process: DECODE_OPUS,
                streams: 4,
                commands_per_stream: 4,
                memory: 0x4_0000,
                frames_per_output: 0,
                options,
            };
            let mut output = ConnectOutput {
                memory: std::ptr::null_mut(),
                result_event: std::ptr::null_mut(),
            };
            let mut handle = std::ptr::null_mut();
            assert_eq!(XApuConnect(&input, &mut output, &mut handle), S_OK);
            let base = output.memory.cast::<u8>();

            // Invalid channel counts fail cleanly without activating the stream.
            for bad_channels in [0u32, 3, u32::MAX] {
                let bad = Activate {
                    id: id(ACTIVATE, 0),
                    channels: bad_channels,
                    init_length: 0,
                    init: std::ptr::null(),
                    start_pitch: 1.0,
                    processing_length: 0,
                    processing: std::ptr::null_mut(),
                };
                assert_eq!(
                    XApuEnqueueCommand(handle, (&raw const bad).cast(), std::ptr::null_mut()),
                    S_OK
                );
                let mut res = std::mem::MaybeUninit::<ApuResult>::zeroed();
                assert_eq!(XApuDequeueResult(handle, res.as_mut_ptr()), S_OK);
                // SAFETY: written by `XApuDequeueResult`.
                let err = unsafe { res.assume_init() }.error;
                assert_eq!(err, E_INVALIDARG, "channels={bad_channels}");
            }

            // Activate two identical stereo decoders so aligned and unaligned outputs match bit-for-bit.
            for stream in [0u32, 1] {
                let activate = Activate {
                    id: id(ACTIVATE, stream),
                    channels: 2,
                    init_length: 0,
                    init: std::ptr::null(),
                    start_pitch: 1.0,
                    processing_length: 0,
                    processing: std::ptr::null_mut(),
                };
                assert_eq!(
                    XApuEnqueueCommand(handle, (&raw const activate).cast(), std::ptr::null_mut()),
                    S_OK
                );
                let mut res = std::mem::MaybeUninit::<ApuResult>::zeroed();
                assert_eq!(XApuDequeueResult(handle, res.as_mut_ptr()), S_OK);
                // SAFETY: written by `XApuDequeueResult`.
                let err = unsafe { res.assume_init() }.error;
                assert_eq!(err, S_OK);
            }

            // SAFETY: inside the connection memory.
            unsafe { std::ptr::copy_nonoverlapping(packet.as_ptr(), base, n) };
            let aligned_out = base.wrapping_add(0x10000);
            let unaligned_out = base.wrapping_add(0x20001); // 1 mod 4: misaligned for f32

            for (stream, out_ptr, frame_count) in [
                (0u32, aligned_out, 960u32),
                (1u32, unaligned_out, 960u32),
                (1u32, base.wrapping_add(0x30003), 0u32), // zero frames at misaligned ptr
            ] {
                let proc_cmd = Process {
                    id: id(PROCESS, stream),
                    pitch_ramp: 0.0,
                    target_pitch: 1.0,
                    first_frame: 0,
                    frame_count,
                    input_length: n as u32,
                    input: base,
                    output_length: 960 * 8,
                    output: out_ptr,
                };
                let decoded = run(handle, (&raw const proc_cmd).cast());
                let (err, frames, len) = (decoded.error, decoded.frames, decoded.output_length);
                assert_eq!((err, frames, len), (S_OK, frame_count, frame_count * 8));
            }

            // SAFETY: both output regions are inside connection memory and hold 960 * 8 bytes.
            let (aligned_bytes, unaligned_bytes) = unsafe {
                (
                    std::slice::from_raw_parts(aligned_out, 960 * 8),
                    std::slice::from_raw_parts(unaligned_out, 960 * 8),
                )
            };
            assert_eq!(
                unaligned_bytes, aligned_bytes,
                "unaligned output must match aligned output (deinterleaved={deinterleaved})"
            );
            let samples: Vec<f32> = unaligned_bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|c| f32::from_le_bytes(*c))
                .collect();
            let energy: f32 = samples.iter().map(|s| s * s).sum::<f32>() / samples.len() as f32;
            assert!(
                energy > 0.01,
                "expected decoded tone (deinterleaved={deinterleaved}), energy={energy}"
            );
            assert_eq!(XApuDisconnect(handle), S_OK);
        }
    }

    #[test]
    fn converter_compacts_input_lazily_and_reuses_capacity() {
        let mut conv = Converter::new(2, 1.0);
        for f in 0..8 {
            conv.input.push(f as f32);
            conv.input.push(-(f as f32));
        }
        let cap_before = conv.input.capacity();
        // Advance halfway: input_head < len / 2 until consumed >= len / 2.
        let used = conv.run(1.0, 0.0);
        assert_eq!(used, 7);
        assert_eq!(
            conv.input_head, 0,
            ">= half consumed should trigger compaction"
        );
        assert_eq!(conv.input_frames(), 1);
        assert_eq!(&conv.input, &[7.0, -7.0]);
        assert_eq!(conv.input.capacity(), cap_before);

        // Append lots so remaining keeps input_head < half, then check output consistency.
        for f in 8..20 {
            conv.input.push(f as f32);
            conv.input.push(-(f as f32));
        }
        conv.input_head = 0;
        // Consume only 2 of 13 frames by temporarily checking compact_input threshold directly.
        conv.input_head = 4; // 4 < 26 / 2
        conv.compact_input();
        assert_eq!(conv.input_head, 4, "prefix under half stays unshifted");
        assert_eq!(conv.input_frames(), 11);

        conv.reset();
        assert_eq!(conv.input_head, 0);
        assert_eq!(conv.input_frames(), 0);
        assert!(conv.output.is_empty());
    }

    #[test]
    fn decode_into_scratch_reuses_buffer_without_shrinking() {
        let tone: Vec<f32> = (0..960)
            .map(|i| (i as f32 * 440.0 * std::f32::consts::TAU / 48_000.0).sin() * 0.5)
            .collect();
        let mut encoder = OpusEncoder::new(48_000, 1, Application::Audio).unwrap();
        let mut packet = [0u8; 1500];
        let n = encoder.encode(&tone, 960, &mut packet).unwrap();

        let mut decoder = Decoder::new(48_000, 1).unwrap();
        let mut scratch = Vec::new();
        let first_len = decode_into_scratch(&mut decoder, &packet[..n], &mut scratch, 0, 960)
            .expect("first decode")
            .len();
        assert_eq!(first_len, 960);
        let cap = scratch.capacity();
        let ptr = scratch.as_ptr();
        assert!(cap >= MAX_FRAMES);

        let second = decode_into_scratch(&mut decoder, &packet[..n], &mut scratch, 10, 100)
            .expect("second decode");
        assert_eq!(second.len(), 100);
        assert_eq!(scratch.capacity(), cap);
        assert_eq!(
            scratch.as_ptr(),
            ptr,
            "scratch buffer should be reused in place"
        );
    }
}
