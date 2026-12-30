#pragma once
#include "protocol_engine.hpp"

#ifdef PROVER
namespace zkevm {

// Optional offline pass. Blinds and digits in this private scratch file
// belong to one proof only. No transcript challenges are needed here.
inline void prepareBlockImages(const OsakaVk &vk, const PublicStatement96 &pub,
                               const array<TableRowBuffer,OsakaVk::NUM_TABLES> &rows,
                               const string &path, bool gpu) {
    if (gpu) initOsakaMetal(vk);
    int flags = O_CREAT | O_EXCL | O_WRONLY;
#ifdef _WIN32
    flags |= O_BINARY;
#endif
    const int fd = open(path.c_str(),flags,0600);
    require(fd >= 0, "cannot create private block image file");
    FILE *stream = fdopen(fd,"wb");
    if (!stream) {
        close(fd);
        unlink(path.c_str());
        throw std::runtime_error("cannot open block image stream");
    }
    try {
        auto write = [&](const void *p, size_t n) {
            require(fwrite(p,1,n,stream)==n, "writing block images");
        };
        auto secret = osUrandom32();
        const auto &key = publicB4Key(gpu);
        OuterPublicKeys pk(1);
        BlockImage image(gpu);
        vector<u64> tag;
        write(&pub,sizeof(pub));
        int global = 0;
        double start = nowMs();
        for (int t = 0; t < OsakaVk::NUM_TABLES; ++t) {
            int lanes = int(std::bit_ceil(std::max<size_t>(1,(rows[t].numRows+K_COLS-1)/K_COLS)));
            int height = int(vk.tables[t].n)*lanes;
            constexpr int tile = GramEpoch::ROWS*2;
            for (int off = 0; off < height; off += tile) {
                int live = std::min(height-off,tile);
                int blocks = (live+H_BLK-1)/H_BLK;
                size_t pitch = blocks*(H_BLK/32);
                vector<u32> w(pitch*K_COLS), v(w.size());
                visitConePacks(vk,pub,t,rows[t],size_t(K_COLS)*lanes/64,false,
                    [&](size_t pack, const auto &, const auto &wires, const auto &values) {
                        scatterPack64({wires.data()+off/lanes,size_t(live/lanes)},
                                      {values.data()+off/lanes,size_t(live/lanes)},
                                      lanes,64*pack,pitch,w.data(),v.data());
                    });
                for (int b = 0; b < blocks; ++b,++global) {
                    image.build(key,w.data(),blocks,b,global,secret,gpu);
                    pk.col_u1.commit_cols_fast_slots(image.digits.data(),image.digits.size(),1,
                        BlockImage::Layout::U1_RINGS,BlockImage::Layout::U1_RANK,tag);
                    write(tag.data(),tag.size()*sizeof(u64));
                    write(image.digits.data(),image.digits.size());
                    write(image.blinds.data(),image.blinds.size()*sizeof(i32));
                }
                fprintf(stderr,"IMAGES %s count=%d ms=%.3f\n",vk.tables[t].name.c_str(),
                        global,nowMs()-start);
            }
        }
        require(fflush(stream)==0, "flushing block images");
        fclose(stream);
    } catch (...) {
        fclose(stream);
        unlink(path.c_str());
        throw;
    }
}
} // namespace zkevm
#endif
