ENTRY(solve)
SECTIONS {
    . = 0x1000;
    .text : { *(.entry) *(.text*) }
    .rodata : { *(.rodata*) *(.srodata*) }
    .data : { *(.data*) *(.sdata*) }
}
