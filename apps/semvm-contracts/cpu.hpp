#pragma once

// The shared receipt driver only defines init_backend in Metal builds.
// Linux uses libspliff's native CPU pool and thread limit.
namespace receipt {
inline constexpr bool init_backend(const char *) { return false; }
}
