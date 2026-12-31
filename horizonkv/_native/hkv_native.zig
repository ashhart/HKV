//! HorizonKV Native Zig Engine (`hkv_native.zig`)
//!
//! Shared native core for BOTH HorizonKV (Python via C ABI) and TensorFold (direct `@import`).
//! Zero external library dependencies (no OpenSSL/libcrypto required):
//!   1. Hardware-accelerated AES-256-GCM batch record AEAD via Zig stdlib
//!      `std.crypto.aead.aes_gcm.Aes256Gcm` (ARMv8 Crypto / x86-64 AES-NI+PCLMULQDQ),
//!      100% wire-exact with `horizonkv/crypto.py` (`[4B BE epoch | ciphertext | 16B tag]`),
//!      multi-threaded with `std.Thread`, anti-rollback epoch enforcement, and fail-closed
//!      `secureZero` on authentication failure.
//!   2. Multi-threaded POSIX `pread()` striping (up to 16 threads, 4 KiB sector-aligned chunks,
//!      zero Python GIL) for high-QD NVMe bandwidth on macOS and Linux.
//!   3. Zero-unpack `@Vector` SIMD float32 Higham-certified Super-Box and MLA DC-Box scoring
//!      directly over packed `int8` + hardware `f16` structured records.
//!
//! Build shared library (Zig 0.17+):
//!   zig build-lib -dynamic -OReleaseFast -mcpu=native -lc horizonkv/_native/hkv_native.zig

const std = @import("std");
const builtin = @import("builtin");
const crypto = std.crypto;
const Aes256Gcm = crypto.aead.aes_gcm.Aes256Gcm;
const mem = std.mem;
const math = std.math;
const Thread = std.Thread;

pub const radix = @import("hkv_radix.zig");
pub const wht = @import("hkv_wht.zig");
pub const eps_attn = @import("hkv_eps.zig");
comptime {
    _ = radix;
    _ = wht;
    _ = eps_attn;
}

extern "c" fn pread(fd: c_int, buf: [*]u8, count: usize, offset: i64) isize;

const HEADER_BYTES: usize = 20; // 4-byte BE uint32 epoch + 16-byte GCM tag
const MAX_AEAD_THREADS: usize = 8;
const MAX_PREAD_THREADS: usize = 16;
const MAX_SCORE_THREADS: usize = 12;

// ---------------------------------------------------------------------------
// Public Capabilities & Version Exports
// ---------------------------------------------------------------------------

pub export fn hkv_native_version() c_int {
    return 600; // v0.6.0 (adds hkv_wht.zig RHT 2/3/4-bit + QJL & hkv_eps.zig certified eps-exact moment residual)
}

pub export fn hkv_has_simd() c_int {
    return switch (builtin.cpu.arch) {
        .aarch64, .aarch64_be, .x86_64 => 1,
        else => 0,
    };
}

pub export fn hkv_has_aead() c_int {
    return 1; // Built-in std.crypto.aead.aes_gcm.Aes256Gcm (zero OpenSSL dep)
}

// ---------------------------------------------------------------------------
// 1. Multi-Threaded AES-256-GCM Batch Record Encryption & Decryption
// ---------------------------------------------------------------------------

const EncJob = struct {
    key: [32]u8,
    aad_prefix: []const u8,
    epoch: u32,
    start_idx: u64,
    i_lo: usize,
    i_hi: usize,
    plain_rec_bytes: usize,
    in_plain: [*]const u8,
    out_enc: [*]u8,
    status: c_int = 0,
};

fn encWorker(job: *EncJob) void {
    const aad_len = job.aad_prefix.len + 12;
    var stack_aad: [256]u8 = undefined;
    var heap_aad: ?[]u8 = null;
    const aad: []u8 = if (aad_len <= stack_aad.len)
        stack_aad[0..aad_len]
    else blk: {
        const buf = std.heap.c_allocator.alloc(u8, aad_len) catch {
            job.status = -1;
            return;
        };
        heap_aad = buf;
        break :blk buf;
    };
    defer {
        crypto.secureZero(u8, aad);
        if (heap_aad) |b| std.heap.c_allocator.free(b);
    }

    @memcpy(aad[0..job.aad_prefix.len], job.aad_prefix);
    const nonce_slice = aad[job.aad_prefix.len..][0..12];

    const plain_sz = job.plain_rec_bytes;
    const disk_sz = plain_sz + HEADER_BYTES;
    var i: usize = job.i_lo;
    while (i < job.i_hi) : (i += 1) {
        const rec_id: u64 = job.start_idx + @as(u64, @intCast(i));
        mem.writeInt(u32, nonce_slice[0..4], job.epoch, .big);
        mem.writeInt(u64, nonce_slice[4..12], rec_id, .big);

        const src = job.in_plain[i * plain_sz ..][0..plain_sz];
        const dst = job.out_enc[i * disk_sz ..][0..disk_sz];
        mem.writeInt(u32, dst[0..4], job.epoch, .big);

        const ct_dst = dst[4 .. 4 + plain_sz];
        const tag_dst: *[16]u8 = dst[4 + plain_sz ..][0..16];
        Aes256Gcm.encrypt(ct_dst, tag_dst, src, aad, nonce_slice.*, job.key);
    }
    job.status = 0;
}

/// Idiomatic Zig API: encrypt `count` contiguous fixed-size records starting at `start_idx`.
pub fn encryptRecordsBatch(
    key: [32]u8,
    aad_prefix: []const u8,
    epoch: u32,
    start_idx: u64,
    count: usize,
    plain_rec_bytes: usize,
    in_plain: []const u8,
    out_enc: []u8,
    num_threads: usize,
) c_int {
    if (count == 0) return 0;
    if (plain_rec_bytes == 0 or plain_rec_bytes > 0x3FFFFFFF or aad_prefix.len > 1024) return -1;
    if (in_plain.len < count * plain_rec_bytes) return -1;
    if (out_enc.len < count * (plain_rec_bytes + HEADER_BYTES)) return -1;

    var nt: usize = @min(@max(num_threads, 1), MAX_AEAD_THREADS);
    if (count < 24 or nt == 1) {
        var job = EncJob{
            .key = key,
            .aad_prefix = aad_prefix,
            .epoch = epoch,
            .start_idx = start_idx,
            .i_lo = 0,
            .i_hi = count,
            .plain_rec_bytes = plain_rec_bytes,
            .in_plain = in_plain.ptr,
            .out_enc = out_enc.ptr,
        };
        defer crypto.secureZero(u8, &job.key);
        encWorker(&job);
        return job.status;
    }
    if (nt > count) nt = count;

    var threads: [MAX_AEAD_THREADS]Thread = undefined;
    var jobs: [MAX_AEAD_THREADS]EncJob = undefined;
    const step = (count + nt - 1) / nt;
    var launched: usize = 0;
    var rc: c_int = 0;
    var t: usize = 0;
    while (t < nt) : (t += 1) {
        const lo = t * step;
        if (lo >= count) break;
        const hi = @min(lo + step, count);
        jobs[launched] = EncJob{
            .key = key,
            .aad_prefix = aad_prefix,
            .epoch = epoch,
            .start_idx = start_idx,
            .i_lo = lo,
            .i_hi = hi,
            .plain_rec_bytes = plain_rec_bytes,
            .in_plain = in_plain.ptr,
            .out_enc = out_enc.ptr,
        };
        threads[launched] = Thread.spawn(.{}, encWorker, .{&jobs[launched]}) catch {
            encWorker(&jobs[launched]);
            crypto.secureZero(u8, &jobs[launched].key);
            if (jobs[launched].status != 0 and rc == 0) rc = jobs[launched].status;
            continue;
        };
        launched += 1;
    }

    var j_idx: usize = 0;
    while (j_idx < launched) : (j_idx += 1) {
        threads[j_idx].join();
        crypto.secureZero(u8, &jobs[j_idx].key);
        if (jobs[j_idx].status != 0 and rc == 0) rc = jobs[j_idx].status;
    }
    return rc;
}

pub export fn hkv_aead_encrypt_records(
    key32: ?[*]const u8,
    aad_prefix: ?[*]const u8,
    aad_prefix_len: usize,
    epoch: u32,
    start_idx: u64,
    count: usize,
    plain_rec_bytes: usize,
    in_plain: ?[*]const u8,
    out_enc: ?[*]u8,
    num_threads: c_int,
) c_int {
    if (count == 0) return 0;
    const k_ptr = key32 orelse return -1;
    const a_ptr = aad_prefix orelse return -1;
    const in_ptr = in_plain orelse return -1;
    const out_ptr = out_enc orelse return -1;
    if (plain_rec_bytes == 0 or plain_rec_bytes > 0x3FFFFFFF or aad_prefix_len > 1024) return -1;
    const in_total = math.mul(usize, count, plain_rec_bytes) catch return -1;
    const out_total = math.mul(usize, count, plain_rec_bytes + HEADER_BYTES) catch return -1;
    _ = math.add(u64, start_idx, @as(u64, @intCast(count))) catch return -1;

    var key: [32]u8 = k_ptr[0..32].*;
    defer crypto.secureZero(u8, &key);
    const nt: usize = if (num_threads <= 1) 1 else @intCast(num_threads);
    return encryptRecordsBatch(
        key,
        a_ptr[0..aad_prefix_len],
        epoch,
        start_idx,
        count,
        plain_rec_bytes,
        in_ptr[0..in_total],
        out_ptr[0..out_total],
        nt,
    );
}

const DecJob = struct {
    key: [32]u8,
    aad_prefix: []const u8,
    max_epoch: u32,
    floor_cuts: ?[*]const i64,
    floor_eps: ?[*]const u32,
    n_floors: usize,
    span_start_idx: u64,
    span_count: usize,
    rel_indices: ?[*]const i32,
    i_lo: usize,
    i_hi: usize,
    plain_rec_bytes: usize,
    in_enc: [*]const u8,
    out_plain: [*]u8,
    status: c_int = 0,
    failed_rec_id: u64 = 0,
};

inline fn checkEpoch(
    rec_id: u64,
    ep: u32,
    max_epoch: u32,
    floor_cuts: ?[*]const i64,
    floor_eps: ?[*]const u32,
    n_floors: usize,
) c_int {
    if (ep > max_epoch) return -2;
    if (n_floors > 0) {
        const cuts = floor_cuts orelse return -1;
        const eps = floor_eps orelse return -1;
        var min_ep: u32 = 0;
        var f: usize = 0;
        while (f < n_floors) : (f += 1) {
            if (cuts[f] >= 0 and rec_id >= @as(u64, @intCast(cuts[f])) and eps[f] > min_ep) {
                min_ep = eps[f];
            }
        }
        if (ep < min_ep) return -2;
    }
    return 0;
}

fn decWorker(job: *DecJob) void {
    const aad_len = job.aad_prefix.len + 12;
    var stack_aad: [256]u8 = undefined;
    var heap_aad: ?[]u8 = null;
    const aad: []u8 = if (aad_len <= stack_aad.len)
        stack_aad[0..aad_len]
    else blk: {
        const buf = std.heap.c_allocator.alloc(u8, aad_len) catch {
            job.status = -1;
            return;
        };
        heap_aad = buf;
        break :blk buf;
    };
    defer {
        crypto.secureZero(u8, aad);
        if (heap_aad) |b| std.heap.c_allocator.free(b);
    }

    @memcpy(aad[0..job.aad_prefix.len], job.aad_prefix);
    const nonce_slice = aad[job.aad_prefix.len..][0..12];

    const plain_sz = job.plain_rec_bytes;
    const disk_sz = plain_sz + HEADER_BYTES;
    var i: usize = job.i_lo;
    while (i < job.i_hi) : (i += 1) {
        var rel: usize = i;
        if (job.rel_indices) |rels| {
            const r32 = rels[i];
            if (r32 < 0 or @as(usize, @intCast(r32)) >= job.span_count) {
                job.status = -4;
                job.failed_rec_id = @intCast(i);
                return;
            }
            rel = @intCast(r32);
        }
        const rec_id: u64 = job.span_start_idx + @as(u64, @intCast(rel));
        const src = job.in_enc[rel * disk_sz ..][0..disk_sz];
        const dst = job.out_plain[i * plain_sz ..][0..plain_sz];

        const ep = mem.readInt(u32, src[0..4], .big);
        const ep_rc = checkEpoch(rec_id, ep, job.max_epoch, job.floor_cuts, job.floor_eps, job.n_floors);
        if (ep_rc != 0) {
            crypto.secureZero(u8, dst);
            job.status = ep_rc;
            job.failed_rec_id = rec_id;
            return;
        }

        mem.writeInt(u32, nonce_slice[0..4], ep, .big);
        mem.writeInt(u64, nonce_slice[4..12], rec_id, .big);

        const ct_src = src[4 .. 4 + plain_sz];
        const tag: [16]u8 = src[4 + plain_sz ..][0..16].*;
        Aes256Gcm.decrypt(dst, ct_src, tag, aad, nonce_slice.*, job.key) catch {
            crypto.secureZero(u8, dst);
            job.status = -3;
            job.failed_rec_id = rec_id;
            return;
        };
    }
    job.status = 0;
}

pub export fn hkv_aead_decrypt_records(
    key32: ?[*]const u8,
    aad_prefix: ?[*]const u8,
    aad_prefix_len: usize,
    max_epoch: u32,
    floor_cuts: ?[*]const i64,
    floor_eps: ?[*]const u32,
    n_floors: usize,
    span_start_idx: u64,
    span_count: usize,
    rel_indices: ?[*]const i32,
    out_count: usize,
    plain_rec_bytes: usize,
    in_enc: ?[*]const u8,
    out_plain: ?[*]u8,
    num_threads: c_int,
    out_failed_rec_id: ?*u64,
) c_int {
    if (out_count == 0) return 0;
    const k_ptr = key32 orelse return -1;
    const a_ptr = aad_prefix orelse return -1;
    const in_ptr = in_enc orelse return -1;
    const out_ptr = out_plain orelse return -1;
    if (plain_rec_bytes == 0 or plain_rec_bytes > 0x3FFFFFFF or aad_prefix_len > 1024) return -1;
    if (rel_indices == null and out_count > span_count) return -4;
    const out_total = math.mul(usize, out_count, plain_rec_bytes) catch return -1;
    _ = math.mul(usize, span_count, plain_rec_bytes + HEADER_BYTES) catch return -1;
    _ = math.add(u64, span_start_idx, @as(u64, @intCast(span_count))) catch return -1;

    var key: [32]u8 = k_ptr[0..32].*;
    defer crypto.secureZero(u8, &key);

    var nt: usize = if (num_threads <= 1) 1 else @min(@as(usize, @intCast(num_threads)), MAX_AEAD_THREADS);
    if (out_count < 24 or nt == 1) {
        var job = DecJob{
            .key = key,
            .aad_prefix = a_ptr[0..aad_prefix_len],
            .max_epoch = max_epoch,
            .floor_cuts = floor_cuts,
            .floor_eps = floor_eps,
            .n_floors = n_floors,
            .span_start_idx = span_start_idx,
            .span_count = span_count,
            .rel_indices = rel_indices,
            .i_lo = 0,
            .i_hi = out_count,
            .plain_rec_bytes = plain_rec_bytes,
            .in_enc = in_ptr,
            .out_plain = out_ptr,
        };
        defer crypto.secureZero(u8, &job.key);
        decWorker(&job);
        if (job.status != 0) {
            crypto.secureZero(u8, out_ptr[0..out_total]);
            if (out_failed_rec_id) |p| p.* = job.failed_rec_id;
        }
        return job.status;
    }
    if (nt > out_count) nt = out_count;

    var threads: [MAX_AEAD_THREADS]Thread = undefined;
    var jobs: [MAX_AEAD_THREADS]DecJob = undefined;
    const step = (out_count + nt - 1) / nt;
    var launched: usize = 0;
    var rc: c_int = 0;
    var fail_id: u64 = 0;
    var t: usize = 0;
    while (t < nt) : (t += 1) {
        const lo = t * step;
        if (lo >= out_count) break;
        const hi = @min(lo + step, out_count);
        jobs[launched] = DecJob{
            .key = key,
            .aad_prefix = a_ptr[0..aad_prefix_len],
            .max_epoch = max_epoch,
            .floor_cuts = floor_cuts,
            .floor_eps = floor_eps,
            .n_floors = n_floors,
            .span_start_idx = span_start_idx,
            .span_count = span_count,
            .rel_indices = rel_indices,
            .i_lo = lo,
            .i_hi = hi,
            .plain_rec_bytes = plain_rec_bytes,
            .in_enc = in_ptr,
            .out_plain = out_ptr,
        };
        threads[launched] = Thread.spawn(.{}, decWorker, .{&jobs[launched]}) catch {
            decWorker(&jobs[launched]);
            crypto.secureZero(u8, &jobs[launched].key);
            if (jobs[launched].status != 0 and rc == 0) {
                rc = jobs[launched].status;
                fail_id = jobs[launched].failed_rec_id;
            }
            continue;
        };
        launched += 1;
    }

    var j_idx: usize = 0;
    while (j_idx < launched) : (j_idx += 1) {
        threads[j_idx].join();
        crypto.secureZero(u8, &jobs[j_idx].key);
        if (jobs[j_idx].status != 0 and rc == 0) {
            rc = jobs[j_idx].status;
            fail_id = jobs[j_idx].failed_rec_id;
        }
    }
    if (rc != 0) {
        crypto.secureZero(u8, out_ptr[0..out_total]);
        if (out_failed_rec_id) |p| p.* = fail_id;
    }
    return rc;
}

// ---------------------------------------------------------------------------
// 2. Multi-Threaded POSIX pread() Striping (4 KiB aligned, zero Python GIL)
// ---------------------------------------------------------------------------

const PreadJob = struct {
    fd: c_int,
    dst: [*]u8,
    len: usize,
    off: i64,
    status: c_int = 0,
};

fn preadWorker(job: *PreadJob) void {
    var done: usize = 0;
    while (done < job.len) {
        const n = pread(job.fd, job.dst + done, job.len - done, job.off + @as(i64, @intCast(done)));
        if (n < 0) {
            if (std.c._errno().* == @backingInt(std.posix.E.INTR)) continue;
            job.status = -5; // EIO
            return;
        }
        if (n == 0) {
            job.status = -5; // Unexpected EOF
            return;
        }
        done += @intCast(n);
    }
    job.status = 0;
}

pub export fn hkv_pread_parallel(
    fd: c_int,
    out_buf: ?[*]u8,
    length: usize,
    offset: i64,
    num_threads: c_int,
) c_int {
    if (length == 0) return 0;
    const dst = out_buf orelse return -22;
    if (fd < 0 or offset < 0) return -22;
    _ = math.add(i64, offset, @as(i64, @intCast(length))) catch return -22;

    const nt: usize = if (num_threads <= 1) 1 else @min(@as(usize, @intCast(num_threads)), MAX_PREAD_THREADS);
    if (length < 524288 or nt == 1) {
        var job = PreadJob{ .fd = fd, .dst = dst, .len = length, .off = offset };
        preadWorker(&job);
        return job.status;
    }

    var chunk = (length + nt - 1) / nt;
    chunk = ((chunk + 4095) / 4096) * 4096;

    var threads: [MAX_PREAD_THREADS]Thread = undefined;
    var jobs: [MAX_PREAD_THREADS]PreadJob = undefined;
    var launched: usize = 0;
    var rc: c_int = 0;
    var pos: usize = 0;
    var t: usize = 0;
    while (t < nt and pos < length) : (t += 1) {
        const take = @min(chunk, length - pos);
        jobs[launched] = PreadJob{
            .fd = fd,
            .dst = dst + pos,
            .len = take,
            .off = offset + @as(i64, @intCast(pos)),
        };
        threads[launched] = Thread.spawn(.{}, preadWorker, .{&jobs[launched]}) catch {
            preadWorker(&jobs[launched]);
            if (jobs[launched].status != 0 and rc == 0) {
                rc = jobs[launched].status;
                break; // ALWAYS fall through to join already-spawned threads!
            }
            pos += take;
            continue;
        };
        launched += 1;
        pos += take;
    }

    var j_idx: usize = 0;
    while (j_idx < launched) : (j_idx += 1) {
        threads[j_idx].join();
        if (jobs[j_idx].status != 0 and rc == 0) rc = jobs[j_idx].status;
    }
    return rc;
}

// ---------------------------------------------------------------------------
// 3. Zero-Unpack Adaptive-Width @Vector SIMD Higham-Certified Box Scoring
//    with L3-Aware Prefetching & Persistent Physical-Core Worker Pool
// ---------------------------------------------------------------------------

const VecLen: usize = if (builtin.cpu.arch == .x86_64 and std.Target.x86.featureSetHas(builtin.cpu.features, .avx512f))
    16
else if (builtin.cpu.arch == .x86_64 and std.Target.x86.featureSetHas(builtin.cpu.features, .avx2))
    8
else
    4;

const VecF = @Vector(VecLen, f32);
const VecI = @Vector(VecLen, i32);
const VecU = @Vector(VecLen, u32);
const VecI8 = @Vector(VecLen, i8);

const Q_TILE: usize = 4;

fn parseSysfsSize(buf: []const u8) usize {
    var val: usize = 0;
    var i: usize = 0;
    while (i < buf.len and buf[i] >= '0' and buf[i] <= '9') : (i += 1) {
        val = val *| 10 +| (buf[i] - '0');
    }
    if (val == 0) return 0;
    if (i < buf.len) {
        switch (buf[i]) {
            'K', 'k' => return val *| 1024,
            'M', 'm' => return val *| (1024 * 1024),
            'G', 'g' => return val *| (1024 * 1024 * 1024),
            else => {},
        }
    }
    return val;
}

fn readSysfsFile(path_z: [*:0]const u8, out: []u8) ?[]const u8 {
    if (builtin.os.tag != .linux) return null;
    const f = std.c.fopen(path_z, "r") orelse return null;
    defer _ = std.c.fclose(f);
    const n = std.c.fread(out.ptr, 1, out.len, f);
    if (n == 0) return null;
    return out[0..n];
}

fn formatZ(buf: []u8, comptime fmt: []const u8, args: anytype) ?[*:0]const u8 {
    if (buf.len < 2) return null;
    const s = std.fmt.bufPrint(buf[0 .. buf.len - 1], fmt, args) catch return null;
    buf[s.len] = 0;
    return @ptrCast(buf.ptr);
}

fn detectL3CacheBytes() usize {
    if (builtin.os.tag != .linux) return 0;
    var buf: [64]u8 = undefined;
    var path_buf: [96]u8 = undefined;
    var idx: usize = 0;
    while (idx < 6) : (idx += 1) {
        const lv_path = formatZ(&path_buf, "/sys/devices/system/cpu/cpu0/cache/index{d}/level", .{idx}) orelse continue;
        const lv = readSysfsFile(lv_path, &buf) orelse continue;
        if (lv.len == 0 or lv[0] != '3') continue;
        const sz_path = formatZ(&path_buf, "/sys/devices/system/cpu/cpu0/cache/index{d}/size", .{idx}) orelse continue;
        const sz = readSysfsFile(sz_path, &buf) orelse continue;
        const bytes = parseSysfsSize(sz);
        if (bytes > 0) return bytes;
    }
    return 0;
}

fn parseFirstUint(s: []const u8) ?usize {
    var i: usize = 0;
    while (i < s.len and (s[i] < '0' or s[i] > '9')) : (i += 1) {}
    if (i >= s.len) return null;
    var v: usize = 0;
    while (i < s.len and s[i] >= '0' and s[i] <= '9') : (i += 1) {
        v = v *| 10 +| (s[i] - '0');
    }
    return v;
}

const CpuTopology = struct {
    cpus: [MAX_SCORE_THREADS]usize = @splat(0),
    total: usize = 0,
    physical: usize = 0,
    l3_bytes: usize = 0,
};

fn discoverTopology() CpuTopology {
    var topo = CpuTopology{ .l3_bytes = detectL3CacheBytes() };
    if (builtin.os.tag != .linux) {
        const n = Thread.getCpuCount() catch 1;
        topo.physical = @max(1, @min(n, MAX_SCORE_THREADS));
        topo.total = topo.physical;
        return topo;
    }

    var mask: std.os.linux.cpu_set_t = @splat(0);
    const rc = std.os.linux.sched_getaffinity(0, @sizeOf(std.os.linux.cpu_set_t), &mask);
    if (std.os.linux.errno(rc) != .SUCCESS) {
        const n = Thread.getCpuCount() catch 1;
        topo.physical = @max(1, @min(n, MAX_SCORE_THREADS));
        topo.total = topo.physical;
        return topo;
    }

    const bits = @bitSizeOf(usize);
    var secondary: [MAX_SCORE_THREADS]usize = @splat(0);
    var sec_n: usize = 0;
    var path_buf: [96]u8 = undefined;
    var content_buf: [64]u8 = undefined;

    for (mask, 0..) |word_init, wi| {
        var w = word_init;
        while (w != 0) {
            const bit = @ctz(w);
            const cpu = wi * bits + bit;
            w &= w - 1;

            var is_primary = true;
            if (formatZ(&path_buf, "/sys/devices/system/cpu/cpu{d}/topology/thread_siblings_list", .{cpu})) |sib_path| {
                if (readSysfsFile(sib_path, &content_buf)) |txt| {
                    if (parseFirstUint(txt)) |first_sib| {
                        is_primary = (first_sib == cpu);
                    }
                }
            }

            if (is_primary) {
                if (topo.physical < MAX_SCORE_THREADS) {
                    topo.cpus[topo.physical] = cpu;
                    topo.physical += 1;
                }
            } else {
                if (sec_n < MAX_SCORE_THREADS) {
                    secondary[sec_n] = cpu;
                    sec_n += 1;
                }
            }
        }
    }

    topo.total = topo.physical;
    var s: usize = 0;
    while (s < sec_n and topo.total < MAX_SCORE_THREADS) : (s += 1) {
        topo.cpus[topo.total] = secondary[s];
        topo.total += 1;
    }
    if (topo.physical == 0) {
        topo.physical = 1;
        topo.total = 1;
    }
    return topo;
}

const SavedAffinity = struct {
    valid: bool = false,
    mask: if (builtin.os.tag == .linux) std.os.linux.cpu_set_t else u8 = if (builtin.os.tag == .linux) @splat(0) else 0,
};

fn pinCurrentThread(cpu: usize) void {
    if (builtin.os.tag != .linux) return;
    const bits = @bitSizeOf(usize);
    var set: std.os.linux.cpu_set_t = @splat(0);
    if (cpu >= set.len * bits) return;
    set[cpu / bits] = @as(usize, 1) << @intCast(cpu % bits);
    _ = std.os.linux.sched_setaffinity(0, &set) catch {};
}

fn pinCallerScoped(cpu: usize) SavedAffinity {
    var saved: SavedAffinity = .{};
    if (builtin.os.tag != .linux) return saved;
    const bits = @bitSizeOf(usize);
    if (cpu >= saved.mask.len * bits) return saved;
    if (std.os.linux.errno(std.os.linux.sched_getaffinity(0, @sizeOf(std.os.linux.cpu_set_t), &saved.mask)) != .SUCCESS) return saved;
    var set: std.os.linux.cpu_set_t = @splat(0);
    set[cpu / bits] = @as(usize, 1) << @intCast(cpu % bits);
    if (mem.eql(usize, &saved.mask, &set)) return saved;
    std.os.linux.sched_setaffinity(0, &set) catch return saved;
    saved.valid = true;
    return saved;
}

fn restoreCallerScoped(saved: SavedAffinity) void {
    if (builtin.os.tag != .linux) return;
    if (!saved.valid) return;
    std.os.linux.sched_setaffinity(0, &saved.mask) catch {};
}

inline fn prefetchRecord(ptr: [*]const u8, bytes: usize, comptime nta: bool) void {
    const loc: u2 = if (nta) 0 else 3;
    var off: usize = 0;
    while (off < bytes) : (off += 64) {
        @prefetch(ptr + off, .{ .rw = .read, .locality = loc, .cache = .data });
    }
}

inline fn readF16AsF32(ptr: [*]const u8) f32 {
    const bits = mem.readInt(u16, ptr[0..2], .little);
    const h: f16 = @bitCast(bits);
    return @floatCast(h);
}

inline fn dotI8PairSimd(
    qp: [*]const f32,
    qn: [*]const f32,
    qf: [*]const f32,
    bmin: [*]const i8,
    bmax: [*]const i8,
    dim: usize,
) struct { ub: f32, mid: f32 } {
    var v_ub: VecF = @splat(0.0);
    var v_mid: VecF = @splat(0.0);
    const v_half: VecF = @splat(0.5);
    var d: usize = 0;
    while (d + VecLen <= dim) : (d += VecLen) {
        const mnv: VecI8 = bmin[d..][0..VecLen].*;
        const mxv: VecI8 = bmax[d..][0..VecLen].*;
        const mn_f: VecF = @floatFromInt(@as(VecI, mnv));
        const mx_f: VecF = @floatFromInt(@as(VecI, mxv));
        const mid_f: VecF = (mn_f + mx_f) * v_half;
        const qp_v: VecF = qp[d..][0..VecLen].*;
        const qn_v: VecF = qn[d..][0..VecLen].*;
        const qf_v: VecF = qf[d..][0..VecLen].*;
        v_ub = @mulAdd(VecF, qp_v, mx_f, v_ub);
        v_ub = @mulAdd(VecF, qn_v, mn_f, v_ub);
        v_mid = @mulAdd(VecF, qf_v, mid_f, v_mid);
    }
    var ub_s: f32 = @reduce(.Add, v_ub);
    var mid_s: f32 = @reduce(.Add, v_mid);
    while (d < dim) : (d += 1) {
        const mn: f32 = @floatFromInt(bmin[d]);
        const mx: f32 = @floatFromInt(bmax[d]);
        ub_s += qp[d] * mx + qn[d] * mn;
        mid_s += qf[d] * (0.5 * (mn + mx));
    }
    return .{ .ub = ub_s, .mid = mid_s };
}

/// Process Q_TILE (4) query heads per box load: unpacks bmin/bmax i8->f32 and
/// computes mid = 0.5*(bmin+bmax) ONCE across 4 query heads instead of 4x.
inline fn dotI8PairSimdTile4(
    qp_base: [*]const f32,
    qn_base: [*]const f32,
    qf_base: [*]const f32,
    q_stride: usize,
    bmin: [*]const i8,
    bmax: [*]const i8,
    dim: usize,
) struct { ub: [Q_TILE]f32, mid: [Q_TILE]f32 } {
    var v_ub: [Q_TILE]VecF = @splat(@splat(0.0));
    var v_mid: [Q_TILE]VecF = @splat(@splat(0.0));
    const v_half: VecF = @splat(0.5);
    var d: usize = 0;
    while (d + VecLen <= dim) : (d += VecLen) {
        const mnv: VecI8 = bmin[d..][0..VecLen].*;
        const mxv: VecI8 = bmax[d..][0..VecLen].*;
        const mn_f: VecF = @floatFromInt(@as(VecI, mnv));
        const mx_f: VecF = @floatFromInt(@as(VecI, mxv));
        const mid_f: VecF = (mn_f + mx_f) * v_half;
        inline for (0..Q_TILE) |k| {
            const off = k * q_stride + d;
            const qp_v: VecF = qp_base[off..][0..VecLen].*;
            const qn_v: VecF = qn_base[off..][0..VecLen].*;
            const qf_v: VecF = qf_base[off..][0..VecLen].*;
            v_ub[k] = @mulAdd(VecF, qp_v, mx_f, v_ub[k]);
            v_ub[k] = @mulAdd(VecF, qn_v, mn_f, v_ub[k]);
            v_mid[k] = @mulAdd(VecF, qf_v, mid_f, v_mid[k]);
        }
    }
    var ub_s: [Q_TILE]f32 = undefined;
    var mid_s: [Q_TILE]f32 = undefined;
    inline for (0..Q_TILE) |k| {
        ub_s[k] = @reduce(.Add, v_ub[k]);
        mid_s[k] = @reduce(.Add, v_mid[k]);
    }
    while (d < dim) : (d += 1) {
        const mn: f32 = @floatFromInt(bmin[d]);
        const mx: f32 = @floatFromInt(bmax[d]);
        const mid_v: f32 = 0.5 * (mn + mx);
        inline for (0..Q_TILE) |k| {
            const off = k * q_stride + d;
            ub_s[k] += qp_base[off] * mx + qn_base[off] * mn;
            mid_s[k] += qf_base[off] * mid_v;
        }
    }
    return .{ .ub = ub_s, .mid = mid_s };
}

/// Exact integer SIMD L2 norm of per-coordinate max(|bmin|, |bmax|).
/// Each lane's squared max is <= 128^2 = 16384; accumulating in u32 chunks of
/// up to 16384 elements (<= 2.68e8 per lane) into u64 is overflow-free and
/// bit-exact with scalar f64 accumulation.
inline fn boxMaxL2F64(bmin: [*]const i8, bmax: [*]const i8, dim: usize) f64 {
    var total_u64: u64 = 0;
    var d: usize = 0;
    while (d + VecLen <= dim) {
        var acc: VecU = @splat(0);
        const chunk_end = @min(dim, d + 4096 * VecLen);
        while (d + VecLen <= chunk_end) : (d += VecLen) {
            const mnv: VecI8 = bmin[d..][0..VecLen].*;
            const mxv: VecI8 = bmax[d..][0..VecLen].*;
            const av: VecU = @abs(@as(VecI, mnv));
            const bv: VecU = @abs(@as(VecI, mxv));
            const mv: VecU = @max(av, bv);
            acc += mv * mv;
        }
        total_u64 += @as(u64, @reduce(.Add, acc));
    }
    while (d < dim) : (d += 1) {
        const a: u32 = @abs(@as(i32, bmin[d]));
        const b: u32 = @abs(@as(i32, bmax[d]));
        const m: u64 = @max(a, b);
        total_u64 += m * m;
    }
    return @sqrt(@as(f64, @floatFromInt(total_u64)));
}

const MlaBoxJob = struct {
    qc_pos: [*]const f32,
    qc_neg: [*]const f32,
    qc: [*]const f32,
    qpe_pos: [*]const f32,
    qpe_neg: [*]const f32,
    qpe: [*]const f32,
    qc_l2: [*]const f64,
    qpe_l2: [*]const f64,
    nq: usize,
    d_c: usize,
    d_pe: usize,
    raw_boxes: [*]const u8,
    rec_stride: usize,
    n_boxes: usize,
    c_dc: f64,
    c_dpe: f64,
    out_ub: [*]f32,
    out_mid: [*]f32,
    use_nta: bool,
};

fn mlaBoxRange(comptime nta: bool, job: *const MlaBoxJob, b_lo: usize, b_hi: usize) void {
    const d_c = job.d_c;
    const d_pe = job.d_pe;
    const off_bmax_c = d_c;
    const off_bmin_pe = 2 * d_c;
    const off_bmax_pe = 2 * d_c + d_pe;
    const off_sc_c = 2 * d_c + 2 * d_pe;
    const off_sc_pe = off_sc_c + 2;
    const pf_bytes = off_sc_pe + 2;
    const pf_ahead: usize = 2;

    var b: usize = b_lo;
    while (b < b_hi) : (b += 1) {
        if (b + pf_ahead < b_hi) {
            prefetchRecord(job.raw_boxes + (b + pf_ahead) * job.rec_stride, pf_bytes, nta);
        }
        const rec = job.raw_boxes + b * job.rec_stride;
        const bmin_c: [*]const i8 = @ptrCast(rec);
        const bmax_c: [*]const i8 = @ptrCast(rec + off_bmax_c);
        const bmin_pe: [*]const i8 = @ptrCast(rec + off_bmin_pe);
        const bmax_pe: [*]const i8 = @ptrCast(rec + off_bmax_pe);
        const sc_c = readF16AsF32(rec + off_sc_c);
        const sc_pe = readF16AsF32(rec + off_sc_pe);

        const kc_term = job.c_dc * boxMaxL2F64(bmin_c, bmax_c, d_c) * @as(f64, sc_c);
        const kpe_term = job.c_dpe * boxMaxL2F64(bmin_pe, bmax_pe, d_pe) * @as(f64, sc_pe);

        var q: usize = 0;
        while (q + Q_TILE <= job.nq) : (q += Q_TILE) {
            const rc = dotI8PairSimdTile4(
                job.qc_pos + q * d_c,
                job.qc_neg + q * d_c,
                job.qc + q * d_c,
                d_c,
                bmin_c,
                bmax_c,
                d_c,
            );
            const rpe = dotI8PairSimdTile4(
                job.qpe_pos + q * d_pe,
                job.qpe_neg + q * d_pe,
                job.qpe + q * d_pe,
                d_pe,
                bmin_pe,
                bmax_pe,
                d_pe,
            );
            inline for (0..Q_TILE) |k| {
                const qk = q + k;
                const margin: f32 = @floatCast(job.qc_l2[qk] * kc_term + job.qpe_l2[qk] * kpe_term);
                const idx = qk * job.n_boxes + b;
                job.out_ub[idx] = rc.ub[k] * sc_c + rpe.ub[k] * sc_pe + margin;
                job.out_mid[idx] = rc.mid[k] * sc_c + rpe.mid[k] * sc_pe;
            }
        }
        while (q < job.nq) : (q += 1) {
            const rc = dotI8PairSimd(
                job.qc_pos + q * d_c,
                job.qc_neg + q * d_c,
                job.qc + q * d_c,
                bmin_c,
                bmax_c,
                d_c,
            );
            const rpe = dotI8PairSimd(
                job.qpe_pos + q * d_pe,
                job.qpe_neg + q * d_pe,
                job.qpe + q * d_pe,
                bmin_pe,
                bmax_pe,
                d_pe,
            );
            const margin: f32 = @floatCast(job.qc_l2[q] * kc_term + job.qpe_l2[q] * kpe_term);
            const idx = q * job.n_boxes + b;
            job.out_ub[idx] = rc.ub * sc_c + rpe.ub * sc_pe + margin;
            job.out_mid[idx] = rc.mid * sc_c + rpe.mid * sc_pe;
        }
    }
}

fn runMlaBoxRange(ctx: *const anyopaque, lo: usize, hi: usize) void {
    const job: *const MlaBoxJob = @ptrCast(@alignCast(ctx));
    if (job.use_nta) {
        mlaBoxRange(true, job, lo, hi);
    } else {
        mlaBoxRange(false, job, lo, hi);
    }
}

const SboxJob = struct {
    q_pos: [*]const f32,
    q_neg: [*]const f32,
    q_f: [*]const f32,
    q_l2: [*]const f64,
    h_idx: usize,
    di: usize,
    raw_sboxes: [*]const u8,
    rec_stride: usize,
    inv_sq: f32,
    c_d: f64,
    sum_guard: f32,
    out_ub: [*]f32,
    out_mid: [*]f32,
    use_nta: bool,
};

fn sboxRange(comptime nta: bool, job: *const SboxJob, b_lo: usize, b_hi: usize) void {
    const di = job.di;
    const off_bmax = di;
    const off_bs = 2 * di;
    const pf_bytes = off_bs + 2;
    const pf_ahead: usize = 4;

    var b: usize = b_lo;
    while (b < b_hi) : (b += 1) {
        if (b + pf_ahead < b_hi) {
            prefetchRecord(job.raw_sboxes + (b + pf_ahead) * job.rec_stride, pf_bytes, nta);
        }
        const rec = job.raw_sboxes + b * job.rec_stride;
        const bmin: [*]const i8 = @ptrCast(rec);
        const bmax: [*]const i8 = @ptrCast(rec + off_bmax);
        const bs = readF16AsF32(rec + off_bs);
        const k_term = job.c_d * boxMaxL2F64(bmin, bmax, di) * @as(f64, bs);

        var acc_ub: f32 = 0.0;
        var acc_mid: f32 = 0.0;
        var h: usize = 0;
        while (h + Q_TILE <= job.h_idx) : (h += Q_TILE) {
            const r = dotI8PairSimdTile4(
                job.q_pos + h * di,
                job.q_neg + h * di,
                job.q_f + h * di,
                di,
                bmin,
                bmax,
                di,
            );
            inline for (0..Q_TILE) |k| {
                const u = r.ub[k] * bs + @as(f32, @floatCast(job.q_l2[h + k] * k_term));
                const m = r.mid[k] * bs;
                if (u > 0.0) acc_ub += u;
                if (m > 0.0) acc_mid += m;
            }
        }
        while (h < job.h_idx) : (h += 1) {
            const r = dotI8PairSimd(
                job.q_pos + h * di,
                job.q_neg + h * di,
                job.q_f + h * di,
                bmin,
                bmax,
                di,
            );
            const u = r.ub * bs + @as(f32, @floatCast(job.q_l2[h] * k_term));
            const m = r.mid * bs;
            if (u > 0.0) acc_ub += u;
            if (m > 0.0) acc_mid += m;
        }
        const ub_base: f32 = acc_ub * job.inv_sq;
        job.out_ub[b] = ub_base + job.sum_guard * ub_base;
        job.out_mid[b] = acc_mid * job.inv_sq;
    }
}

fn runSboxRange(ctx: *const anyopaque, lo: usize, hi: usize) void {
    const job: *const SboxJob = @ptrCast(@alignCast(ctx));
    if (job.use_nta) {
        sboxRange(true, job, lo, hi);
    } else {
        sboxRange(false, job, lo, hi);
    }
}

// Persistent physical-core spin-wait worker pool for box scoring (Linux/macOS POSIX pthreads).
// Eliminates per-layer pthread_create/join latency while keeping workers pinned 1:1 to
// physical cores first (avoiding SMT L1D/L2/AVX-512 pipe contention on e.g. 9800X3D).
const RangeFn = *const fn (*const anyopaque, usize, usize) void;

const ScorePool = struct {
    const max_workers = MAX_SCORE_THREADS - 1;
    const spin_iters: usize = 40_000;

    call_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
    wake_mu: std.c.pthread_mutex_t = std.c.PTHREAD_MUTEX_INITIALIZER,
    wake_cv: std.c.pthread_cond_t = std.c.PTHREAD_COND_INITIALIZER,

    topo_ready: bool = false,
    topo: CpuTopology = .{},
    spawned: usize = 0,
    workers: [max_workers]Thread = undefined,

    // Reusable scratch buffers (eliminates per-query malloc/free under call_mu)
    scratch_f32: []f32 = &.{},
    scratch_f64: []f64 = &.{},

    generation: std.atomic.Value(usize) align(64) = .init(0),
    active_workers: std.atomic.Value(usize) align(64) = .init(0),
    done_count: std.atomic.Value(usize) align(64) = .init(0),
    parked_count: std.atomic.Value(usize) align(64) = .init(0),

    cur_fn: RangeFn = undefined,
    cur_ctx: *const anyopaque = undefined,
    cur_total: usize = 0,
    cur_nt: usize = 1,

    fn ensureTopo(self: *ScorePool) void {
        if (!self.topo_ready) {
            self.topo = discoverTopology();
            self.topo_ready = true;
        }
    }

    fn ensureScratch(self: *ScorePool, need_f32: usize, need_f64: usize) bool {
        const alloc = std.heap.c_allocator;
        if (self.scratch_f32.len < need_f32) {
            const next = alloc.alloc(f32, need_f32) catch return false;
            if (self.scratch_f32.len > 0) alloc.free(self.scratch_f32);
            self.scratch_f32 = next;
        }
        if (self.scratch_f64.len < need_f64) {
            const next = alloc.alloc(f64, need_f64) catch return false;
            if (self.scratch_f64.len > 0) alloc.free(self.scratch_f64);
            self.scratch_f64 = next;
        }
        return true;
    }

    fn ensureWorkers(self: *ScorePool, want_workers: usize, start_gen: usize) usize {
        const cap = @min(want_workers, max_workers);
        while (self.spawned < cap) {
            const id = self.spawned;
            self.workers[id] = Thread.spawn(.{}, workerMain, .{ self, id, start_gen }) catch break;
            self.spawned += 1;
        }
        return self.spawned;
    }

    fn workerMain(self: *ScorePool, id: usize, start_gen: usize) void {
        // Worker id runs slice id + 1; pin to physical core id + 1 when topology is known.
        if (id + 1 < self.topo.total) {
            pinCurrentThread(self.topo.cpus[id + 1]);
        }
        var seen: usize = start_gen;
        while (true) {
            var spins: usize = 0;
            while (self.generation.load(.acquire) == seen) {
                if (spins < spin_iters) {
                    std.atomic.spinLoopHint();
                    spins += 1;
                } else {
                    _ = std.c.pthread_mutex_lock(&self.wake_mu);
                    _ = self.parked_count.fetchAdd(1, .seq_cst);
                    while (self.generation.load(.seq_cst) == seen) {
                        _ = std.c.pthread_cond_wait(&self.wake_cv, &self.wake_mu);
                    }
                    _ = self.parked_count.fetchSub(1, .seq_cst);
                    _ = std.c.pthread_mutex_unlock(&self.wake_mu);
                }
            }
            seen = self.generation.load(.acquire);
            const active = self.active_workers.load(.acquire);
            if (id < active) {
                const nt = self.cur_nt;
                const total = self.cur_total;
                const slice_idx = id + 1;
                const lo = (slice_idx * total) / nt;
                const hi = ((slice_idx + 1) * total) / nt;
                if (lo < hi) {
                    self.cur_fn(self.cur_ctx, lo, hi);
                }
                _ = self.done_count.fetchAdd(1, .release);
            }
        }
    }

    fn dispatch(self: *ScorePool, func: RangeFn, ctx: *const anyopaque, total: usize, nt_req: usize) void {
        const want = @max(1, @min(nt_req, @min(total, MAX_SCORE_THREADS)));
        if (want == 1) {
            func(ctx, 0, total);
            return;
        }
        const cur_gen = self.generation.load(.acquire);
        const avail_workers = self.ensureWorkers(want - 1, cur_gen);
        const nt = @min(want, avail_workers + 1);
        if (nt == 1) {
            func(ctx, 0, total);
            return;
        }
        const active = nt - 1;
        self.cur_fn = func;
        self.cur_ctx = ctx;
        self.cur_total = total;
        self.cur_nt = nt;
        self.active_workers.store(active, .release);
        self.done_count.store(0, .release);

        // Pin caller to primary physical core 0 during parallel dispatch so it never collides with workers.
        const saved_aff = if (self.topo.total > 0) pinCallerScoped(self.topo.cpus[0]) else SavedAffinity{};
        defer restoreCallerScoped(saved_aff);

        // SeqCst pair with worker parking (Dekker barrier): zero lost wakeups.
        _ = self.generation.fetchAdd(1, .seq_cst);
        if (self.parked_count.load(.seq_cst) > 0) {
            _ = std.c.pthread_mutex_lock(&self.wake_mu);
            _ = std.c.pthread_cond_broadcast(&self.wake_cv);
            _ = std.c.pthread_mutex_unlock(&self.wake_mu);
        }

        // Calling thread executes slice 0 immediately.
        const hi0 = total / nt;
        if (hi0 > 0) {
            func(ctx, 0, hi0);
        }

        // Wait for active workers to finish.
        var spins: usize = 0;
        while (self.done_count.load(.acquire) < active) {
            if (spins < spin_iters) {
                std.atomic.spinLoopHint();
                spins += 1;
            } else {
                Thread.yield() catch {};
            }
        }
    }
};

var g_score_pool: ScorePool = .{};

pub export fn hkv_dcbox_score_mla(
    qc_opt: ?[*]const f32,
    qpe_opt: ?[*]const f32,
    nq_i: c_int,
    d_c_i: c_int,
    d_pe_i: c_int,
    raw_boxes_opt: ?[*]const u8,
    rec_stride: usize,
    n_boxes: usize,
    out_ub_opt: ?[*]f32,
    out_mid_opt: ?[*]f32,
    num_threads: c_int,
) c_int {
    if (n_boxes == 0) return 0;
    const qc = qc_opt orelse return -1;
    const qpe = qpe_opt orelse return -1;
    const raw_boxes = raw_boxes_opt orelse return -1;
    const out_ub = out_ub_opt orelse return -1;
    const out_mid = out_mid_opt orelse return -1;
    if (nq_i <= 0 or d_c_i <= 0 or d_pe_i <= 0) return -1;

    const nq: usize = @intCast(nq_i);
    const d_c: usize = @intCast(d_c_i);
    const d_pe: usize = @intCast(d_pe_i);
    if (rec_stride < 2 * d_c + 2 * d_pe + 4) return -1;

    const pow2_m22: f64 = math.ldexp(@as(f64, 1.0), -22);
    const c_dc: f64 = @as(f64, @floatFromInt(d_c + 4)) * pow2_m22;
    const c_dpe: f64 = @as(f64, @floatFromInt(d_pe + 4)) * pow2_m22;

    if (comptime Thread.use_pthreads) {
        _ = std.c.pthread_mutex_lock(&g_score_pool.call_mu);
        defer _ = std.c.pthread_mutex_unlock(&g_score_pool.call_mu);
        g_score_pool.ensureTopo();

        const n_c = nq * d_c;
        const n_pe = nq * d_pe;
        if (!g_score_pool.ensureScratch(2 * n_c + 2 * n_pe, 2 * nq)) return -1;

        const qc_pos = g_score_pool.scratch_f32[0..n_c];
        const qc_neg = g_score_pool.scratch_f32[n_c .. 2 * n_c];
        const qpe_pos = g_score_pool.scratch_f32[2 * n_c .. 2 * n_c + n_pe];
        const qpe_neg = g_score_pool.scratch_f32[2 * n_c + n_pe .. 2 * n_c + 2 * n_pe];
        const qc_l2 = g_score_pool.scratch_f64[0..nq];
        const qpe_l2 = g_score_pool.scratch_f64[nq .. 2 * nq];

        var q: usize = 0;
        while (q < nq) : (q += 1) {
            var sc2: f64 = 0.0;
            var d: usize = 0;
            while (d < d_c) : (d += 1) {
                const v = qc[q * d_c + d];
                qc_pos[q * d_c + d] = if (v > 0.0) v else 0.0;
                qc_neg[q * d_c + d] = if (v < 0.0) v else 0.0;
                sc2 += @as(f64, v) * @as(f64, v);
            }
            qc_l2[q] = @sqrt(sc2);

            var spe2: f64 = 0.0;
            d = 0;
            while (d < d_pe) : (d += 1) {
                const v = qpe[q * d_pe + d];
                qpe_pos[q * d_pe + d] = if (v > 0.0) v else 0.0;
                qpe_neg[q * d_pe + d] = if (v < 0.0) v else 0.0;
                spe2 += @as(f64, v) * @as(f64, v);
            }
            qpe_l2[q] = @sqrt(spe2);
        }

        const l3 = g_score_pool.topo.l3_bytes;
        const index_bytes = n_boxes *| rec_stride;
        const use_nta = (l3 > 0) and (index_bytes > (l3 * 3) / 4);

        const job = MlaBoxJob{
            .qc_pos = qc_pos.ptr,
            .qc_neg = qc_neg.ptr,
            .qc = qc,
            .qpe_pos = qpe_pos.ptr,
            .qpe_neg = qpe_neg.ptr,
            .qpe = qpe,
            .qc_l2 = qc_l2.ptr,
            .qpe_l2 = qpe_l2.ptr,
            .nq = nq,
            .d_c = d_c,
            .d_pe = d_pe,
            .raw_boxes = raw_boxes,
            .rec_stride = rec_stride,
            .n_boxes = n_boxes,
            .c_dc = c_dc,
            .c_dpe = c_dpe,
            .out_ub = out_ub,
            .out_mid = out_mid,
            .use_nta = use_nta,
        };

        const nt: usize = if (n_boxes < 256)
            1
        else if (num_threads <= 0)
            g_score_pool.topo.physical
        else
            @min(@as(usize, @intCast(num_threads)), MAX_SCORE_THREADS);

        g_score_pool.dispatch(runMlaBoxRange, @ptrCast(&job), n_boxes, nt);
        return 0;
    }

    // Fallback for non-POSIX platforms (Windows): single-call allocation & Thread.spawn.
    const alloc = std.heap.c_allocator;
    const qc_pos = alloc.alloc(f32, nq * d_c) catch return -1;
    defer alloc.free(qc_pos);
    const qc_neg = alloc.alloc(f32, nq * d_c) catch return -1;
    defer alloc.free(qc_neg);
    const qpe_pos = alloc.alloc(f32, nq * d_pe) catch return -1;
    defer alloc.free(qpe_pos);
    const qpe_neg = alloc.alloc(f32, nq * d_pe) catch return -1;
    defer alloc.free(qpe_neg);
    const qc_l2 = alloc.alloc(f64, nq) catch return -1;
    defer alloc.free(qc_l2);
    const qpe_l2 = alloc.alloc(f64, nq) catch return -1;
    defer alloc.free(qpe_l2);

    var q: usize = 0;
    while (q < nq) : (q += 1) {
        var sc2: f64 = 0.0;
        var d: usize = 0;
        while (d < d_c) : (d += 1) {
            const v = qc[q * d_c + d];
            qc_pos[q * d_c + d] = if (v > 0.0) v else 0.0;
            qc_neg[q * d_c + d] = if (v < 0.0) v else 0.0;
            sc2 += @as(f64, v) * @as(f64, v);
        }
        qc_l2[q] = @sqrt(sc2);

        var spe2: f64 = 0.0;
        d = 0;
        while (d < d_pe) : (d += 1) {
            const v = qpe[q * d_pe + d];
            qpe_pos[q * d_pe + d] = if (v > 0.0) v else 0.0;
            qpe_neg[q * d_pe + d] = if (v < 0.0) v else 0.0;
            spe2 += @as(f64, v) * @as(f64, v);
        }
        qpe_l2[q] = @sqrt(spe2);
    }

    const job = MlaBoxJob{
        .qc_pos = qc_pos.ptr,
        .qc_neg = qc_neg.ptr,
        .qc = qc,
        .qpe_pos = qpe_pos.ptr,
        .qpe_neg = qpe_neg.ptr,
        .qpe = qpe,
        .qc_l2 = qc_l2.ptr,
        .qpe_l2 = qpe_l2.ptr,
        .nq = nq,
        .d_c = d_c,
        .d_pe = d_pe,
        .raw_boxes = raw_boxes,
        .rec_stride = rec_stride,
        .n_boxes = n_boxes,
        .c_dc = c_dc,
        .c_dpe = c_dpe,
        .out_ub = out_ub,
        .out_mid = out_mid,
        .use_nta = false,
    };
    runMlaBoxRange(@ptrCast(&job), 0, n_boxes);
    return 0;
}

pub export fn hkv_sbox_score_qwen4(
    q_f_opt: ?[*]const f32,
    h_idx_i: c_int,
    di_i: c_int,
    raw_sboxes_opt: ?[*]const u8,
    rec_stride: usize,
    n_sboxes: usize,
    inv_sq: f32,
    out_ub_opt: ?[*]f32,
    out_mid_opt: ?[*]f32,
) c_int {
    if (n_sboxes == 0) return 0;
    const q_f = q_f_opt orelse return -1;
    const raw_sboxes = raw_sboxes_opt orelse return -1;
    const out_ub = out_ub_opt orelse return -1;
    const out_mid = out_mid_opt orelse return -1;
    if (h_idx_i <= 0 or di_i <= 0) return -1;

    const h_idx: usize = @intCast(h_idx_i);
    const di: usize = @intCast(di_i);
    if (rec_stride < 2 * di + 2) return -1;

    const c_d: f64 = @as(f64, @floatFromInt(di + 4)) * math.ldexp(@as(f64, 1.0), -22);
    const sum_guard: f32 = @floatCast(@as(f64, @floatFromInt(h_idx + 2)) * math.ldexp(@as(f64, 1.0), -22));

    if (comptime Thread.use_pthreads) {
        _ = std.c.pthread_mutex_lock(&g_score_pool.call_mu);
        defer _ = std.c.pthread_mutex_unlock(&g_score_pool.call_mu);
        g_score_pool.ensureTopo();

        const n_q = h_idx * di;
        if (!g_score_pool.ensureScratch(2 * n_q, h_idx)) return -1;
        const q_pos = g_score_pool.scratch_f32[0..n_q];
        const q_neg = g_score_pool.scratch_f32[n_q .. 2 * n_q];
        const q_l2 = g_score_pool.scratch_f64[0..h_idx];

        var h: usize = 0;
        while (h < h_idx) : (h += 1) {
            var s2: f64 = 0.0;
            var d: usize = 0;
            while (d < di) : (d += 1) {
                const v = q_f[h * di + d];
                q_pos[h * di + d] = if (v > 0.0) v else 0.0;
                q_neg[h * di + d] = if (v < 0.0) v else 0.0;
                s2 += @as(f64, v) * @as(f64, v);
            }
            q_l2[h] = @sqrt(s2);
        }

        const l3 = g_score_pool.topo.l3_bytes;
        const index_bytes = n_sboxes *| rec_stride;
        const use_nta = (l3 > 0) and (index_bytes > (l3 * 3) / 4);

        const job = SboxJob{
            .q_pos = q_pos.ptr,
            .q_neg = q_neg.ptr,
            .q_f = q_f,
            .q_l2 = q_l2.ptr,
            .h_idx = h_idx,
            .di = di,
            .raw_sboxes = raw_sboxes,
            .rec_stride = rec_stride,
            .inv_sq = inv_sq,
            .c_d = c_d,
            .sum_guard = sum_guard,
            .out_ub = out_ub,
            .out_mid = out_mid,
            .use_nta = use_nta,
        };

        const nt: usize = if (n_sboxes < 512) 1 else g_score_pool.topo.physical;
        g_score_pool.dispatch(runSboxRange, @ptrCast(&job), n_sboxes, nt);
        return 0;
    }

    const alloc = std.heap.c_allocator;
    const q_pos = alloc.alloc(f32, h_idx * di) catch return -1;
    defer alloc.free(q_pos);
    const q_neg = alloc.alloc(f32, h_idx * di) catch return -1;
    defer alloc.free(q_neg);
    const q_l2 = alloc.alloc(f64, h_idx) catch return -1;
    defer alloc.free(q_l2);

    var h: usize = 0;
    while (h < h_idx) : (h += 1) {
        var s2: f64 = 0.0;
        var d: usize = 0;
        while (d < di) : (d += 1) {
            const v = q_f[h * di + d];
            q_pos[h * di + d] = if (v > 0.0) v else 0.0;
            q_neg[h * di + d] = if (v < 0.0) v else 0.0;
            s2 += @as(f64, v) * @as(f64, v);
        }
        q_l2[h] = @sqrt(s2);
    }

    const job = SboxJob{
        .q_pos = q_pos.ptr,
        .q_neg = q_neg.ptr,
        .q_f = q_f,
        .q_l2 = q_l2.ptr,
        .h_idx = h_idx,
        .di = di,
        .raw_sboxes = raw_sboxes,
        .rec_stride = rec_stride,
        .inv_sq = inv_sq,
        .c_d = c_d,
        .sum_guard = sum_guard,
        .out_ub = out_ub,
        .out_mid = out_mid,
        .use_nta = false,
    };
    runSboxRange(@ptrCast(&job), 0, n_sboxes);
    return 0;
}
