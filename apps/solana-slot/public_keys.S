// Linked only into the standalone verifier.
.const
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
