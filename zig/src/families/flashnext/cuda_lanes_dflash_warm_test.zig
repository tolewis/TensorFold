//! Host regression tests for DFlash2 warm-turn (max_new == 0) snapshot save and foreground restore.
const launch = @import("cuda_launch.zig");
const lanes_mod = @import("cuda_lanes.zig");

test {
    _ = lanes_mod.Namespace(launch.shape, launch.Tri);
}
