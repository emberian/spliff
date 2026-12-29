#ifdef __APPLE__
.const
.global _public_parameters
.balign 64
_public_parameters:
#else
#ifdef _WIN32
.section .rdata,"dr"
#else
.section .rodata
#endif
.global public_parameters
.balign 64
public_parameters:
#endif
.incbin "build/parameters.bin"
#ifdef __ELF__
.section .note.GNU-stack,"",@progbits
#endif
