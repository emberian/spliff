#pragma once
// Immutable wire octets. Each transcript includes the terminating NUL.
// Keep these independent of the display name and of the build directory.
#define PC_WIRE_PREFIX "\x61\x73\x74\x72\x61"
#define PC_CUDA_TRANSCRIPT_V1 PC_WIRE_PREFIX "/\x63\x6f\x6c\x61\x62/v1"
