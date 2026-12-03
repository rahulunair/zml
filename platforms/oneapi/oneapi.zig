const std = @import("std");
const builtin = @import("builtin");

const bazel = @import("bazel");
const bazel_builtin = @import("bazel_builtin");
const c = @import("c");
const pjrt = @import("pjrt");
const platforms_options = @import("platforms/options");
const stdx = @import("stdx");

const log = std.log.scoped(.@"zml/platforms/oneapi");

pub fn isEnabled() bool {
    return platforms_options.oneapi_enabled;
}

fn hasOneApiDevice(io: std.Io) bool {
    var dir = std.Io.Dir.openDirAbsolute(io, "/dev/dri", .{ .iterate = true }) catch return false;
    defer dir.close(io);

    var it = dir.iterate();
    while (it.next(io) catch null) |entry| {
        if (std.mem.startsWith(u8, entry.name, "renderD")) {
            return true;
        }
    }

    return false;
}

fn setupOneAPIEnv(driver_path: [:0]const u8) void {
    _ = c.setenv("CCL_LOG_LEVEL", c.getenv("CCL_LOG_LEVEL") orelse "error", 1);
    _ = c.setenv("CCL_ATL_TRANSPORT", "ofi", 1);
    _ = c.setenv("FI_PROVIDER", "shm", 1);
    // collective-permute through oneccl recv/send often relies on sycl d2d memcpy underneath,
    // that doesn't work because of peer residency likely this:
    // https://github.com/intel/compute-runtime/issues/953
    _ = c.setenv("XLA_ONECCL_COLLECTIVE_PERMUTE_BYPASS_SYCL_P2P", "1", 1);
    // Above this size oneCCL's SYCL all-reduce switches to its large-message algorithm. With one
    // process driving several devices, that algorithm's staging copy can fail with
    // UR_RESULT_ERROR_OUT_OF_DEVICE_MEMORY while plenty of memory is free (seen on Arc Pro B70
    // once collective-permutes ran first). Prefill all-reduces pass the plugin's 32 MiB default
    // at a few thousand tokens, so keep all-reduce on the simple algorithm, as the plugin already
    // does for all-gather. That algorithm writes straight into peer device buffers when the
    // devices have P2P access. oneCCL 2022.2 picks it on Arc for every size in multi-thread mode,
    // so this can go once the plugin ships 2022.2.
    _ = c.setenv("CCL_SYCL_ALLREDUCE_SIMPLE_THRESHOLD", "1073741824", 0);
    _ = c.setenv("ONEAPI_DEVICE_SELECTOR", "level_zero:*", 0);
    _ = c.setenv("ZE_ENABLE_ALT_DRIVERS", driver_path, 0);
}

pub fn load(_: std.mem.Allocator, io: std.Io) !*const pjrt.Api {
    if (comptime !isEnabled()) {
        return error.Unavailable;
    }

    if (comptime builtin.os.tag != .linux) {
        return error.Unavailable;
    }

    if (!hasOneApiDevice(io)) {
        return error.Unavailable;
    }

    const r = try bazel.runfiles(bazel_builtin.current_repository);

    var path_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const sandbox_path = try r.rlocation("libzml_oneapi/sandbox", &path_buf) orelse {
        log.err("Failed to find sandbox path for oneAPI runtime", .{});
        return error.FileNotFound;
    };

    var driver_path_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
    const driver_path = try stdx.Io.Dir.path.bufJoinZ(&driver_path_buf, &.{ sandbox_path, "lib", "libze_intel_gpu.so.1" });
    setupOneAPIEnv(driver_path);

    return blk: {
        var lib_path_buf: [std.Io.Dir.max_path_bytes]u8 = undefined;
        const path = try stdx.Io.Dir.path.bufJoinZ(&lib_path_buf, &.{ sandbox_path, "lib", "libzml_oneapi.so" });
        break :blk pjrt.Api.loadFrom(path);
    };
}
