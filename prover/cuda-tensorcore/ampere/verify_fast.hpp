#pragma once
// Verified statements are read-only. A file mapping avoids initializing
// and then overwriting a 2 MiB vector on every standalone invocation.
#if defined(_WIN32) && defined(VERIFIER_ONLY)
class PublicRecords {
    size_t n;
    HANDLE file = INVALID_HANDLE_VALUE, mapping = nullptr;
    u8 *p = nullptr;

  public:
    explicit PublicRecords(size_t n) : n(n) {}
    PublicRecords(const PublicRecords &) = delete;
    ~PublicRecords() {
        if (p)
            UnmapViewOfFile(p);
        if (mapping)
            CloseHandle(mapping);
        if (file != INVALID_HANDLE_VALUE)
            CloseHandle(file);
    }
    void load(const string &path) {
        file = CreateFileA(path.c_str(), GENERIC_READ, FILE_SHARE_READ, nullptr, OPEN_EXISTING,
                           FILE_ATTRIBUTE_NORMAL, nullptr);
        LARGE_INTEGER bytes;
        require(file != INVALID_HANDLE_VALUE && GetFileSizeEx(file, &bytes) && bytes.QuadPart == n,
                "public length");
        mapping = CreateFileMappingW(file, nullptr, PAGE_READONLY, 0, 0, nullptr);
        require(mapping != nullptr, "public mapping");
        p = static_cast<u8 *>(MapViewOfFile(mapping, FILE_MAP_READ, 0, 0, n));
        require(p != nullptr, "public view");
    }
    size_t size() const { return n; }
    u8 *data() const { return p; }
};
static void readExact(const string &path, PublicRecords &pub) { pub.load(path); }
#else
using PublicRecords = vector<u8>;
#endif
