#pragma once
#include "zk_spliff_pcs.hpp"

#ifdef PROVER
namespace zkevm {

// An unlinked stream owns private scratch for the lifetime of one pass.
// Positioned I/O keeps completed tiles outside the process address space.
template<class T>
struct TileStore {
    static_assert(std::is_trivially_copyable_v<T>);
    struct Close { void operator()(FILE *f) const { fclose(f); } };
    std::unique_ptr<FILE,Close> file;

#ifdef _WIN32
    static int transfer(int fd, void *data, size_t bytes, u64 offset, bool write) {
        OVERLAPPED op{};
        op.Offset = DWORD(offset);
        op.OffsetHigh = DWORD(offset>>32);
        auto handle = reinterpret_cast<HANDLE>(_get_osfhandle(fd));
        DWORD n = 0, amount = DWORD(std::min<size_t>(bytes,1u<<28));
        bool ok = write ? WriteFile(handle,data,amount,&n,&op) : ReadFile(handle,data,amount,&n,&op);
        require(ok,"positioned prover scratch I/O");
        return int(n);
    }
    static int pwrite(int fd, const char *data, size_t bytes, u64 offset) {
        return transfer(fd,const_cast<char *>(data),bytes,offset,true);
    }
    static int pread(int fd, char *data, size_t bytes, u64 offset) {
        return transfer(fd,data,bytes,offset,false);
    }
#endif
    void write(size_t offset, std::span<const T> src) {
        if (!file) {
#ifdef _WIN32
            // Keep scratch in the launch directory. Delete on last close.
            auto seed = osUrandom32();
            u64 id;
            memcpy(&id,seed.data(),sizeof(id));
            string name = "osaka-" + std::to_string(id) + ".tmp";
            int fd = _open(name.c_str(),_O_CREAT | _O_EXCL | _O_BINARY | _O_RDWR |
                           _O_TEMPORARY | _O_NOINHERIT,_S_IREAD | _S_IWRITE);
            require(fd >= 0,"creating private prover scratch");
            file.reset(_fdopen(fd,"w+b"));
            if (!file) _close(fd);
#else
            file.reset(tmpfile());
#endif
            require(bool(file),"creating private prover scratch");
        }
        size_t done = 0;
        while (done < src.size_bytes()) {
            auto n = pwrite(fileno(file.get()),reinterpret_cast<const char *>(src.data())+done,
                            src.size_bytes()-done,offset*sizeof(T)+done);
            if (n < 0 && errno == EINTR) continue;
            require(n > 0,"writing private prover scratch");
            done += n;
        }
    }
    void read(size_t offset, std::span<T> dst) const {
        require(bool(file),"missing prover tile");
        size_t done = 0;
        while (done < dst.size_bytes()) {
            auto n = pread(fileno(file.get()),reinterpret_cast<char *>(dst.data())+done,
                           dst.size_bytes()-done,offset*sizeof(T)+done);
            if (n < 0 && errno == EINTR) continue;
            require(n > 0,"reading private prover scratch");
            done += n;
        }
    }
};

// The storage order is (epoch, column, block, packed word). The last
// epoch has its own pitch, rounded up to a whole block.
struct PackedEpochs {
    TileStore<u32> data;
    int blocks = 0;

    void append(int firstCol, int cols, int totalBlocks, const u32 *src) {
        blocks = totalBlocks;
        constexpr int words = H_BLK/32;
        for (int b = 0; b < blocks; b += GramEpoch::BLOCKS) {
            int n = std::min(GramEpoch::BLOCKS,blocks-b);
            size_t offset = (size_t(b)*K_COLS + firstCol*n)*words;
            for (int c = 0; c < cols; ++c) {
                data.write(offset,{src+(size_t(c)*blocks+b)*words,size_t(n)*words});
                offset += n*words;
            }
        }
    }

    template<class Fn>
    void visit(Fn fn, bool gpu = false) const {
        spliff::SharedBuf<u32> buf;
        for (int b = 0; b < blocks; b += GramEpoch::BLOCKS) {
            int n = std::min(GramEpoch::BLOCKS,blocks-b);
            size_t count = size_t(n)*K_COLS*(H_BLK/32);
            if (buf.n != count) buf.alloc(count,gpu);
            data.read(size_t(b)*K_COLS*(H_BLK/32),{buf.p,count});
            fn(b,n,buf);
        }
    }
};

// Only large vectors go to disk. At the end of each sumcheck round,
// store the live prefix and release any large allocation.
struct FieldPlane {
    static constexpr size_t resident = 1<<14;
    TileStore<Fp3> store;
    vector<Fp3> values;
    size_t length = 0;

    void append(size_t offset, std::span<const Fp3> chunk, size_t total) {
        length = total;
        if (total > resident) store.write(offset,chunk);
        else {
            values.resize(total);
            std::copy(chunk.begin(),chunk.end(),values.begin()+offset);
        }
    }
    void load() {
        if (!values.empty()) return;
        values.resize(length);
        store.read(0,values);
    }
    void release() {
        if (length > resident) vector<Fp3>().swap(values);
    }
    void save() {
        length = values.size();
        if (length > resident) {
            store.write(0,values);
            release();
        } else store.file.reset();
    }
    const Fp3 &operator[](size_t i) const { return values[i]; }
    Fp3 &operator[](size_t i) { return values[i]; }
    size_t size() const { return length; }
};

} // namespace zkevm
#endif
