.section .rodata
.balign 64
.global slot_public_key
slot_public_key:
.incbin "slot_key.bin"
.section .note.GNU-stack,"",@progbits
