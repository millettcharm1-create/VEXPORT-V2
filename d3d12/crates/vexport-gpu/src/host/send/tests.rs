//! The sends to copies in the card's memory with runs gathered (`VEXPORT_SEND_GATHER`,
//! `crate::policy::Strategy::SendGather`) and without: where a take puts the bytes, that the gather compiles,
//! and on the card that both put the same bytes where copies put them. Synthetic bytes only; the tests on the card
//! are skipped without one. And a benchmark of both, ignored.

use super::*;

/// Of `lay_out`'s copies: every range is in exactly one of pairs, copies and gathered runs, at its offset and
/// length; gathered runs are of whole words and longer than pairs take; nothing in the memory overlaps.
fn check_layout(ranges: &[Vec<(usize, usize)>], gather: bool) {
    let (copies, total) = lay_out(ranges.iter().map(Vec::as_slice), gather);
    assert_eq!(copies.len(), ranges.len());
    // (from, to) of every place in the memory.
    let mut places: Vec<(u64, u64)> = Vec::new();
    for (ranges, copy) in ranges.iter().zip(&copies) {
        let mut long: Vec<(usize, u64, usize)> = copy.runs.iter().chain(&copy.gathered).copied().collect();
        long.sort_unstable();
        let expected: Vec<(usize, usize)> = ranges.iter().copied().filter(|&(a, b)| !short(a, b - a)).collect();
        assert_eq!(long.iter().map(|&(a, _, n)| (a, a + n)).collect::<Vec<_>>(), expected);
        for &(_, at, n) in &long {
            assert_eq!(at % 16, 0, "a run's bytes lie 16-aligned");
            places.push((at, at + n as u64));
        }
        for &(a, _, n) in &copy.gathered {
            assert!(gather && gathered(a, n), "{a}+{n} is not one to gather");
        }
        if gather {
            assert!(copy.runs.iter().all(|&(a, _, n)| !gathered(a, n)), "a run of whole words was left as a copy");
        }
        let words: usize = ranges.iter().filter(|&&(a, b)| short(a, b - a)).map(|&(a, b)| (b - a) / 4).sum();
        assert_eq!(copy.pairs.1 as usize, words);
        places.push((copy.pairs.0, copy.pairs.0 + words as u64 * 8));
        // The pieces: in order, each at most CHUNK_WORDS words, together each gathered run's words exactly.
        let chunks: Vec<[u32; 3]> = chunks_of(copy).collect();
        assert_eq!(chunks.len(), copy.chunks.1 as usize);
        places.push((copy.chunks.0, copy.chunks.0 + chunks.len() as u64 * 12));
        let mut next = chunks.iter();
        for &(a, at, n) in &copy.gathered {
            let mut words = 0;
            while words < n / 4 {
                let [from, to, count] = *next.next().expect("a piece of every gathered run");
                assert!(count > 0 && count as usize <= CHUNK_WORDS);
                assert_eq!(u64::from(from), at + words as u64 * 4);
                assert_eq!(to as usize, a + words * 4);
                words += count as usize;
            }
            assert_eq!(words, n / 4);
        }
        assert!(next.next().is_none());
        if !gather {
            assert!(copy.gathered.is_empty() && copy.chunks.1 == 0);
        }
    }
    places.retain(|p| p.0 != p.1);
    places.sort_unstable();
    for pair in places.windows(2) {
        assert!(pair[0].1 <= pair[1].0, "two places overlap in the memory: {pair:?}");
    }
    assert!(places.last().is_none_or(|p| p.1 <= total));
}

/// Changed ranges of a few copies: pairs, runs of whole words (one piece, several, with a tail of words), runs not
/// of whole words, and copies with none of a kind.
fn mixed_ranges() -> Vec<Vec<(usize, usize)>> {
    vec![
        vec![
            (0, 4),
            (16, 272),
            (1024, 1284),
            (5000, 5000 + 3 * 4096 + 12),
            (30001, 31000),
            (40000, 40258),
            (65528, 65536 + 8000),
            (100_000, 100_000 + 100 * 1024),
        ],
        vec![(4, 8), (4096, 2 * 4096), (200_000, 200_000 + 1028), (250_001, 250_003)],
        vec![(8, 12)],
        vec![(13, 900)],
        vec![],
    ]
}

#[test]
fn a_take_puts_every_range_once_and_gathers_only_runs_of_whole_words() {
    for gather in [false, true] {
        check_layout(&mixed_ranges(), gather);
        // Many copies, ranges of every kind of length and alignment.
        let many: Vec<Vec<(usize, usize)>> = (0..40usize)
            .map(|c| {
                let mut at = c * 3;
                (0..60usize)
                    .map(|r| {
                        let len = [4, 8, 256, 260, 4096, 4097, 9000, 70_000, 3][(c + r) % 9];
                        let range = (at, at + len);
                        at += len + 4 + (r % 5) * 4;
                        range
                    })
                    .collect()
            })
            .collect();
        check_layout(&many, gather);
    }
    let (copies, _) = lay_out(mixed_ranges().iter().map(Vec::as_slice), true);
    // The first copy: four runs gathered (in 1, 4, 2 and 25 pieces), two left as copies.
    assert_eq!(copies[0].gathered.len(), 4);
    assert_eq!(copies[0].runs.iter().map(|r| r.0).collect::<Vec<_>>(), [30001, 40000]);
    assert_eq!(copies[0].chunks.1, 1 + 4 + 2 + 25);
    assert_eq!(copies[0].pairs.1, 1 + 64);
    assert!(copies[4] == Copy { pairs: (copies[4].pairs.0, 0), chunks: (copies[4].chunks.0, 0), ..Copy::default() });
}

/// The gather compiles with the compiler and target the runtime uses (`pass`): a mistake would only show in the
/// game, as runs sent as copies.
#[test]
fn the_gather_compiles() {
    let code = compile(GATHER, windows::core::s!("main"), windows::core::s!("cs_5_1"));
    assert!(code.is_ok_and(|c| !c.is_empty()), "the gather does not compile");
}

/// The split's text names every time and count, the time in all their sum.
#[test]
fn the_split_says_every_place() {
    let n: Vec<f64> = (0..at::N).map(|i| (i + 1) as f64 * 1e6).collect();
    let text = split_text_of(&n);
    assert!(text.starts_with("; the submitting thread for them per frame: 105.00 ms in all,"), "{text}");
    assert!(text.contains("VEXPORT_SEND_GATHER"));
}

/// Records `f` into a list of the test's own, runs it and waits for it: its own submission, so buffers are back in
/// the common state after.
fn run(host: &Host, f: impl FnOnce(&ID3D12GraphicsCommandList)) {
    // SAFETY: plain objects of the test's own; the list is closed before it runs, and waited for.
    unsafe {
        let device = &host.device;
        let queue: ID3D12CommandQueue = device
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                ..Default::default()
            })
            .unwrap();
        let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None).unwrap();
        f(&list);
        list.Close().unwrap();
        queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        queue.Signal(&fence, 1).unwrap();
        // No event: returns when the fence is there.
        fence.SetEventOnCompletion(1, windows::Win32::Foundation::HANDLE::default()).unwrap();
        assert!(device.GetDeviceRemovedReason().is_ok(), "the card was lost");
    }
}

/// A card side of `bytes`, holding them.
fn card_side(host: &Host, bytes: &[u8]) -> ID3D12Resource {
    let card = host.uav_buffer(bytes.len() as u64).expect("a buffer on the card");
    let (upload, up) = host.upload_buffer(bytes.len() as u64).expect("an upload buffer");
    // SAFETY: the upload buffer's mapping, of that size.
    unsafe { std::ptr::copy_nonoverlapping(bytes.as_ptr(), up, bytes.len()) };
    // SAFETY: an open list; live buffers.
    run(host, |list| unsafe { list.CopyBufferRegion(&card, 0, &upload, 0, bytes.len() as u64) });
    card
}

/// What a card side holds.
fn held(host: &Host, card: &ID3D12Resource, len: usize) -> Vec<u8> {
    let (back, down) = host.shared_buffer(len as u64).expect("a buffer to read back into");
    // SAFETY: an open list; live buffers.
    run(host, |list| unsafe { list.CopyBufferRegion(&back, 0, card, 0, len as u64) });
    // SAFETY: the read-back's mapping; its copy has run.
    unsafe { std::slice::from_raw_parts(down.cast_const(), len) }.to_vec()
}

/// On the card: a take sent with runs gathered puts the same bytes as one sent with a copy command a run, the
/// changed ranges' bytes from the CPU side and nothing else (the bytes between the ranges stay the card's).
#[test]
fn gathered_sends_put_on_the_card_what_copies_put() {
    let Some(host) = crate::host::host() else {
        eprintln!("skipped: no host GPU");
        return;
    };
    if pass(host).is_none_or(|p| p.gather.is_none()) {
        eprintln!("skipped: no scatter or gather pass");
        return;
    }
    const LEN: usize = 256 << 10;
    let ranges = mixed_ranges();
    let card_had = |c: usize| -> Vec<u8> { (0..LEN).map(|i| (i * 7 + i / 300 + c * 11) as u8).collect() };
    let cpu_side: Vec<Vec<u8>> = (0..ranges.len()).map(|c| (0..LEN).map(|i| (i * 13 + 5 + i / 777 + c) as u8).collect()).collect();
    let mut results: Vec<Vec<Vec<u8>>> = Vec::new();
    for gather in [false, true] {
        let cards: Vec<ID3D12Resource> = (0..ranges.len()).map(|c| card_side(host, &card_had(c))).collect();
        let sides: Vec<(usize, &[(usize, usize)])> =
            cpu_side.iter().zip(&ranges).map(|(side, r)| (side.as_ptr() as usize, r.as_slice())).collect();
        let own = take_from(host, &sides, gather).expect("a take");
        assert_eq!(own.copies.iter().any(|c| c.chunks.1 > 0), gather);
        own.settle();
        let targets: Vec<(&ID3D12Resource, bool, bool)> = cards.iter().map(|c| (c, false, false)).collect();
        // SAFETY: an open list of the test's own; live buffers that hold the ranges.
        run(host, |list| unsafe { own.record_into(host, list, &targets) });
        give_back(own.memory());
        let now: Vec<Vec<u8>> = cards.iter().map(|card| held(host, card, LEN)).collect();
        for (c, (now, ranges)) in now.iter().zip(&ranges).enumerate() {
            let mut expected = card_had(c);
            for &(a, b) in ranges {
                expected[a..b].copy_from_slice(&cpu_side[c][a..b]);
            }
            let first = now.iter().zip(&expected).position(|(x, y)| x != y);
            assert!(first.is_none(), "gather {gather}, copy {c}: the card's side differs first at {first:?}");
        }
        results.push(now);
    }
    assert!(results[0] == results[1]);
}

/// The median of `v` (sorted here).
fn median(v: &mut [f64]) -> f64 {
    v.sort_by(f64::total_cmp);
    v[v.len() / 2]
}

/// A benchmark on the card (release build: `cargo test -p vexport-gpu --release -- --ignored --nocapture
/// send_gather_benchmark`): a take of many copies' changed ranges sent with a copy command a run and with the runs
/// gathered, the submitting thread's parts (taking the bytes and waiting for them, recording, closing and sending)
/// and the card's time to the fence, medians of 25 rounds after 3 to warm up.
#[test]
#[ignore = "a benchmark on the card; run it in a release build with --ignored --nocapture"]
fn send_gather_benchmark() {
    let Some(host) = crate::host::host() else {
        eprintln!("skipped: no host GPU");
        return;
    };
    if pass(host).is_none_or(|p| p.gather.is_none()) {
        eprintln!("skipped: no scatter or gather pass");
        return;
    }
    const COPIES: usize = 128;
    const LEN: usize = 1 << 20;
    // Pages of 4 KiB as the write watch finds them; a mix of lengths and pairs as refreshes that send only what
    // changed make; a few big runs.
    let scenarios: [(&str, Box<dyn Fn(usize) -> Vec<(usize, usize)>>); 3] = [
        ("16 pages of 4 KiB a copy", Box::new(|_| (0..16).map(|k| (k * 65536, k * 65536 + 4096)).collect())),
        (
            "24 runs of 260 B to 16 KiB and 40 pairs a copy",
            Box::new(|c| {
                let mut at = (c % 7) * 4;
                let mut out = Vec::new();
                for r in 0..64usize {
                    let len = if r % 8 < 3 { 260 + (r * 1236 + c * 52) % 16_124 } else { 16 + (r % 4) * 16 };
                    let len = len & !3;
                    out.push((at, at + len));
                    at += len + 1024 + (r % 3) * 2048;
                }
                out.retain(|r| r.1 <= LEN);
                out
            }),
        ),
        ("2 runs of 192 KiB a copy", Box::new(|_| vec![(0, 192 << 10), (512 << 10, 704 << 10)])),
    ];
    let cpu_side: Vec<u8> = (0..COPIES * LEN).map(|i| (i * 31 + i / 4099) as u8).collect();
    let cards: Vec<ID3D12Resource> = (0..COPIES).map(|_| host.uav_buffer(LEN as u64).expect("a buffer on the card")).collect();
    let targets: Vec<(&ID3D12Resource, bool, bool)> = cards.iter().map(|c| (c, false, false)).collect();
    // SAFETY: plain objects of the benchmark's own, used one round at a time and waited for.
    let (queue, allocator, list, fence) = unsafe {
        let device = &host.device;
        let queue: ID3D12CommandQueue = device
            .CreateCommandQueue(&D3D12_COMMAND_QUEUE_DESC {
                Type: D3D12_COMMAND_LIST_TYPE_DIRECT,
                ..Default::default()
            })
            .unwrap();
        let allocator: ID3D12CommandAllocator = device.CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT).unwrap();
        let list: ID3D12GraphicsCommandList = device.CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocator, None).unwrap();
        list.Close().unwrap();
        let fence: ID3D12Fence = device.CreateFence(0, D3D12_FENCE_FLAG_NONE).unwrap();
        (queue, allocator, list, fence)
    };
    // Two timestamps around the sends, for the card's own time.
    // SAFETY: plain creation; the frequency of the benchmark's queue.
    let (stamps, frequency) = unsafe {
        let mut heap: Option<ID3D12QueryHeap> = None;
        host.device
            .CreateQueryHeap(&D3D12_QUERY_HEAP_DESC { Type: D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count: 2, NodeMask: 0 }, &mut heap)
            .unwrap();
        (heap.unwrap(), queue.GetTimestampFrequency().unwrap())
    };
    let (stamped, stamp_data) = host.shared_buffer(16).expect("a buffer for the timestamps");
    let mut signal = 0u64;
    for (name, ranges_of) in &scenarios {
        let ranges: Vec<Vec<(usize, usize)>> = (0..COPIES).map(ranges_of).collect();
        let sides: Vec<(usize, &[(usize, usize)])> =
            ranges.iter().enumerate().map(|(c, r)| (cpu_side.as_ptr() as usize + c * LEN, r.as_slice())).collect();
        let bytes: usize = ranges.iter().flatten().map(|r| r.1 - r.0).sum();
        println!("{name}: {COPIES} copies, {} ranges, {:.1} MB", ranges.iter().map(Vec::len).sum::<usize>(), bytes as f64 / 1e6);
        for gather in [false, true] {
            // Milliseconds of: taking and waiting for the bytes, recording, closing and sending, the card to the fence,
            // the card's own time for the sends (timestamps).
            let mut parts: [Vec<f64>; 5] = Default::default();
            let mut commands = (0, 0);
            for round in 0..28 {
                let began = std::time::Instant::now();
                let own = take_from(host, &sides, gather).expect("a take");
                own.settle();
                let taken = began.elapsed();
                // SAFETY: the list's last run was waited for; live buffers that hold the ranges.
                let recorded = unsafe {
                    allocator.Reset().unwrap();
                    list.Reset(&allocator, None).unwrap();
                    list.EndQuery(&stamps, D3D12_QUERY_TYPE_TIMESTAMP, 0);
                    let began = std::time::Instant::now();
                    own.record_into(host, &list, &targets);
                    let recorded = began.elapsed();
                    list.EndQuery(&stamps, D3D12_QUERY_TYPE_TIMESTAMP, 1);
                    list.ResolveQueryData(&stamps, D3D12_QUERY_TYPE_TIMESTAMP, 0, 2, &stamped, 0);
                    recorded
                };
                let began = std::time::Instant::now();
                signal += 1;
                // SAFETY: the closed list of the benchmark's own; the fence waited for with no event.
                unsafe {
                    list.Close().unwrap();
                    queue.ExecuteCommandLists(&[Some(list.cast().unwrap())]);
                }
                let sent = began.elapsed();
                let began = std::time::Instant::now();
                // SAFETY: as above.
                unsafe {
                    queue.Signal(&fence, signal).unwrap();
                    fence.SetEventOnCompletion(signal, windows::Win32::Foundation::HANDLE::default()).unwrap();
                }
                let ran = began.elapsed();
                assert!(unsafe { host.device.GetDeviceRemovedReason() }.is_ok(), "the card was lost");
                // SAFETY: the timestamps' mapping, two ticks; resolved by the list waited for.
                let ticks = unsafe { stamp_data.cast::<u64>().add(1).read_volatile() - stamp_data.cast::<u64>().read_volatile() };
                let card_own = std::time::Duration::from_secs_f64(ticks as f64 / frequency as f64);
                commands = (
                    own.copies.iter().map(|c| c.runs.len()).sum::<usize>(),
                    own.copies.iter().filter(|c| c.pairs.1 > 0).count() + own.copies.iter().filter(|c| c.chunks.1 > 0).count(),
                );
                give_back(own.memory());
                if round >= 3 {
                    for (part, t) in parts.iter_mut().zip([taken, recorded, sent, ran, card_own]) {
                        part.push(t.as_secs_f64() * 1e3);
                    }
                }
            }
            let [take, record, send, card, card_own] = parts.map(|mut p| median(&mut p));
            println!(
                "  gather {}: {} copy commands, {} dispatches; taking {take:.3} ms, recording {record:.3} ms, closing and \
                 sending {send:.3} ms (the submitting thread {:.3} ms); the card to the fence {card:.3} ms, the sends on the \
                 card {card_own:.3} ms",
                if gather { "on " } else { "off" },
                commands.0,
                commands.1,
                take + record + send,
            );
            // What the card holds where the ranges are: the CPU side's bytes.
            for c in [0, COPIES - 1] {
                let now = held(host, &cards[c], LEN);
                for &(a, b) in &ranges[c] {
                    assert!(now[a..b] == cpu_side[c * LEN + a..c * LEN + b], "copy {c}: {a}..{b} is not what was sent");
                }
            }
        }
    }
}
