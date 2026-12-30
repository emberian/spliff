// Shared by the planner and the PTX build. A stacked B4 column can
// contain more bits than an ordinary panel.
pub const MAX_WIDTH: usize = 524288;
pub const KEY_BITS: usize = 32 * 32768;

const _: () = assert!(MAX_WIDTH <= KEY_BITS);
// Packed destinations reserve 19 bits for the physical wire id.
const _: () = assert!(MAX_WIDTH <= 1 << 19);
const _: () = assert!(4 * MAX_WIDTH.div_ceil(256) * 255 * 255 < 1 << 29);
const _: () = assert!(4 * KEY_BITS.div_ceil(256) * 255 * 255 < 1 << 30);
