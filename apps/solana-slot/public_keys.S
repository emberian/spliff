// Linked only into the standalone verifier.
#ifdef __APPLE__
.const
#else
.section .note.GNU-stack,"",@progbits
.section .rodata
#define _cap_directory cap_directory
#define _cap_rows cap_rows
#define _slot_block_rows slot_block_rows
#endif
.balign 64
.global _cap_directory
_cap_directory:
.incbin "directory.bin"
.global _cap_rows
_cap_rows:
.incbin "cap.bin"
.global _slot_block_rows
_slot_block_rows:
.incbin "block.bin"
