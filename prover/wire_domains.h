#pragma once
// Wire octets. Each transcript includes the terminating NUL. These are
// protocol labels, not branding: a later display-name change or a different
// build directory must leave them alone. Editing either line changes every
// Fiat-Shamir transcript and invalidates every pinned fixture digest.
#define PC_WIRE_PREFIX "spliff"
#define PC_CUDA_TRANSCRIPT_V1 PC_WIRE_PREFIX "/spliff/v1"
