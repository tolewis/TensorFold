// WP-2C: the probe's one-line write kernel. The peer IPC pointer arrives as the kernel argument, so a launch on
// device 0 that completes proves the device 1 mapping is usable by device 0's command list.
__attribute__((intel_reqd_sub_group_size(16))) __attribute__((reqd_work_group_size(1, 1, 1)))
__kernel void tf_p2p_probe_write(__global uint *out) { out[0] = 0x2B2Bu; }
