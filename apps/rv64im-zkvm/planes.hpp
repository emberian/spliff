#pragma once
#include "tables.hpp"
namespace execution {
inline u64 fixedValue(const Layout &l, int row, Source type) {
    if (type == ByteData) {
        u64 a = row >> 8, b = row & 255;
        return a | (b << 8) | ((a & b) << 16) | (u64(shiftPair(a, b)) << 24);
    }
    bool io = size_t(row) >= l.romCells();
    if (type == FixedAddr)
        return l.addr(row);
    if (type == FixedData)
        return l.im.init(l.addr(row));
    if (type == Flag)
        return io;
    u64 value = 0;
    if (io)
        memcpy(&value, l.st.io.data() + 8 * (row - l.romCells()), 8);
    return value;
}
struct Plan {
    vector<Table> tables;
    int m = 0, n = 0, bus = 0, mul = 0;
    u64 raw = 0, rows = 0, events = 0;
    explicit Plan(const Layout &l) {
        struct Description {
            TableKind kind;
            int id, count;
            int base = 0;
        };
        vector<Description> order;
        for (int j = 0; j < int(l.runs.size()); ++j) {
            int n = l.runs[j].capacity;
            for (int base = 0; n > 0;) {
                int size = std::bit_ceil(unsigned((n + K - 1) / K)) * K;
                int step = (size >= 65536 && n < size * 7 / 8) ? size / 2 : n;
                order.push_back({Code, j, step, base});
                base += step;
                n -= step;
            }
        }
        if (l.byteTable)
            order.push_back({Bytes, 0, 65536});
        order.push_back({Public, 0, 1});
        order.push_back({Boundary, 0, int(l.fixed())});
        if (l.extra) {
            order.push_back({Extra, 0, int(l.extra)});
            order.push_back({End, 0, 1});
        }
        std::stable_sort(order.begin(), order.end(), [](auto a, auto b) { return a.count > b.count; });
        auto take = [](int &pos, size_t width, int align) {
            size_t total = pos + width;
            require(total <= (1 << 27), "table size");
            int old = pos;
            pos = (total + align - 1) & -align;
            return old;
        };
        for (auto [kind, id, count, base] : order) {
            auto &t = tables.emplace_back(l, kind, id, count);
            t.base = base;
            auto h = t.lanes;
            t.woff = take(m, size_t(h) * t.c.w, 64);
            t.voff = take(n, h * t.c.cone.size(), 64);
            t.boff = take(bus, h * t.ports.size(), 1);
            t.poff = take(mul, h * t.products.size(), 1);
            rows += count;
            events += u64(count) * t.ports.size();
            raw += u64(count) * t.c.w;
        }
        m = (m + H - 1) & -H;
        n = (n + 1023) & -1024;
        require(bus <= 1 << 18 && mul <= 1 << 16, "auxiliary extent");
        bus = std::bit_ceil(unsigned(bus));
    }
    Digest digest() const {
        Hash h("rv64/run-layout/v8");
        for (auto &t : tables) {
            DagHash d;
            d.add({t.kind, t.id, t.active, t.count, t.base, t.lanes, t.woff, t.voff, t.boff, t.poff, t.c.w,
                   int(t.c.nodes.size())});
            for (auto n : t.c.nodes)
                d.add({n.op, n.x, n.y, n.z, n.w});
            d.list(t.c.cone);
            auto form = [&](const Form &f) {
                d.add({int(f.parts.size())});
                for (auto &p : f.parts) {
                    d.add({p.key, p.scale});
                    d.list(p.bits);
                }
            };
            d.add({int(t.ports.size()), int(t.products.size()), int(t.pins.size())});
            for (auto &p : t.ports) {
                d.add({p.sign, p.frequency});
                form(p.value);
            }
            for (auto &p : t.products) {
                form(p.a);
                form(p.b);
                form(p.result);
            }
            for (auto &[s, w] : t.pins) {
                d.add({s});
                for (int b : w)
                    d.add({b});
            }
            h.put(d.finish());
        }
        return h.digest();
    }
};
#ifndef CHECK_ONLY
struct Row {
    const Layout &layout;
    const Trace &trace;
    const Log &log;
    const Table &table;
    const string &fault;
    int row;
    u64 operator()(Slot slot) const {
        auto [type, i, arg] = slot;
        if (table.kind == Bytes) {
            return type == Frequency ? trace.freq[row][i] : fixedValue(layout, row, type);
        }
        if (table.kind == Boundary) {
            if (type == Final)
                return trace.fixed[row].val;
            if (type == Stamp)
                return trace.fixed[row].ts;
            return fixedValue(layout, row, type);
        }
        if (table.kind == Extra || table.kind == End) {
            int j = table.kind == End ? int(trace.sparse.size()) - 1 : row;
            auto &cell = trace.sparse[j];
            u64 prev = j ? trace.sparse[j - 1].key / 8 + 1 : 0;
            if (type == Index)
                return cell.key / 8 + 1 + ((!fault.empty()) && fault == "address" && table.kind == End);
            if (type == Previous)
                return prev;
            if (type == Difference)
                return cell.key / 8 - prev;
            return type == Final ? cell.cell.val : cell.cell.ts;
        }
        auto &group = trace.groups[table.id];
        int index = table.base + row;
        if (type == Active)
            return index < int(group.time.size());
        index = std::min(index, int(group.time.size()) - 1);
        auto time = group.time[index];
        if (type == Register)
            return log.entry(group.snap[index], i) ^
                   u64((!fault.empty()) && fault == "join" && row == table.lanes && table.count > row && i == 10);
        if (type == Clock)
            return time + ((!fault.empty()) && fault == "clock" && !time);
        auto &s = log.rows[time + i];
        if (type == Before)
            return log.memory[s.access].before;
        if (type == Gap)
            return log.memory[s.access].gap ^ ((!fault.empty()) && fault == "stamp" && !s.access);
        if (type == Result)
            return s.z;
        auto d = layout.decoded[layout.runs[table.id].first + i];
        if (type == ShiftParts)
            return shiftPair(u8(s.x >> (arg * 8)), (s.y & 7) | shiftMode(d.op, arg));
        if (type == AndParts)
            return s.x & (d.op >= ADDI ? d.imm : s.y);
        if (type == ByteCarry) {
            bool sub = d.op == SUB || d.op == SUBW;
            u64 b = sub ? ~s.y : (d.op == ADDI || d.op == ADDIW) ? d.imm : s.y;
            u64 carries = (s.x & b) | ((s.x | b) & ~(s.x + b + sub)), z = 0;
            for (int k = 0; k < 8; k++)
                z |= ((carries >> (8 * k + 7)) & 1) << k;
            return z;
        }
        bool div = d.op >= DIV && d.op != MULW;
        bool sign = d.op == DIV || d.op == REM || d.op == DIVW || d.op == REMW;
        auto mag = [&](u64 v) {
            if (d.op >= MULW)
                v = sign ? sx(v, 32) : u32(v);
            return sign && i64(v) < 0 ? 0 - v : v;
        };
        u64 x = mag(s.x), y = mag(s.y), k = div ? (y ? x / y : ~0ull) : x, r = div ? (y ? x % y : x) : 0;
        if ((!fault.empty()) && fault == "div" && time + i + 1 == log.rows.size()) {
            --k;
            r += y;
        }
        if (type == Quotient)
            return k;
        if (type == Remainder)
            return r;
        if (type == Low)
            return k * y;
        if (type == High)
            return (u128(k) * y) >> 64;
        u64 carry = 0;
        for (int j = 0; j <= arg; j++) {
            if (j < 4)
                carry += u16(r >> (j * 16));
            for (int b = std::max(j - 3, 0); b <= std::min(3, j); b++)
                carry += u64(u16(k >> (16 * b))) * u16(y >> (16 * (j - b)));
            carry >>= 16;
        }
        return carry;
    }
};
#endif
struct Planes {
    const Plan &s;
    Shared<u32> w, v;
    struct Aux {
        int live = 0;
        bool device = false;
        vector<const Form::Part *> parts;
        std::unique_ptr<Shared<u32>> data;
    };
    vector<Aux> taps;
    vector<array<u32, 2>> freq;
    Planes(const Plan &s, bool read)
        : s(s), w(read ? 1 : K * size_t(s.m / 32)), v(read ? 1 : K * size_t(s.n / 32)) {
#if !defined(CHECK_ONLY) && defined(_WIN32)
        if (gpu) {
            w.b->clear();
            v.b->clear();
        }
#else
        memset(w.p, 0, w.size());
        memset(v.p, 0, v.size());
#endif
    }
#ifndef CHECK_ONLY
    void unpack(const Layout &l,const Trace &trace,const Log &log,const string &fault,
                const Table &t,Aux &aux){
        using Op4=array<u32,4>;
        u32 h=t.lanes,n=h*K,pitch=n/32;
        // Raw inputs form one bit stream per instance, with no padding
        // between them. A record names at most 32 consecutive bits.
        struct Input {
            u32 slot, pos, width;
        };
        vector<Input> inputs;
        u32 stream=0;
        vector<Op4> slots, destinations, program;
        vector<vector<Op4>> levels(1);
        vector<int> depth(t.c.nodes.size());
        vector<bool> used(t.c.nodes.size());
        for(int j:t.c.cone) used[j]=true;
        for(auto p:aux.parts) for(auto b:p->bits) used[b]=true;
        for(int i=int(used.size())-1;i>=2;i--){
            auto a=t.c.nodes[i];
            if((used[i]||a.w>=0)&&a.op!=Circuit::Raw) used[a.x]=used[a.y]=used[a.z]=true;
        }
        for(u32 i=2;i<t.c.nodes.size();i++){
            auto a=t.c.nodes[i];
            if(a.w>=0) destinations.push_back({i,(t.woff+a.w*h)/32,u32(s.m/32),0});
            if(a.op==Circuit::Raw){
                if(a.y==0) inputs.push_back({u32(a.x),stream,0});
                if(a.y%32==0) slots.push_back({stream,i,0,0});
                require(!inputs.empty() && inputs.back().slot==u32(a.x) && inputs.back().width==u32(a.y) &&
                        a.y<64,"raw input order");
                slots.back()[2]++;
                inputs.back().width++;
                stream++;
            } else if(used[i]||a.w>=0) {
                int d=depth[i]=1+std::max({depth[a.x],depth[a.y],depth[a.z]});
                if(d>=int(levels.size())) levels.resize(d+1);
                levels[d].push_back({u32(a.x),u32(a.y),a.op==Circuit::Carry?u32(a.z):~0u,i});
            }
        }
        for(u32 j=0;j<t.c.cone.size();j++)
            destinations.push_back({u32(t.c.cone[j]),(t.voff+j*h)/32,u32(s.n/32),1});
        for(auto &level:levels) program.insert(program.end(),level.begin(),level.end());
        u32 words=(stream+31)/32;
        Shared<u32> raw(size_t(n)*words, true), bits(pitch*t.c.nodes.size()), indices(32*aux.parts.size());
        Shared<Op4> layout(slots.size()), dst(destinations.size()), ops(std::max<size_t>(1,program.size()));
        std::copy(slots.begin(),slots.end(),layout.p);
        std::copy(destinations.begin(),destinations.end(),dst.p);
        std::copy(program.begin(),program.end(),ops.p);
        std::fill_n(indices.p,indices.n,0);
        for(size_t j=0;j<aux.parts.size();j++) {
            auto &v=aux.parts[j]->bits;
            std::copy(v.begin(),v.end(),indices.p+32*j);
        }
        std::optional<Span> lap;
        lap.emplace("pack.rows");
        par(64,[&](int chunk){
            u32 first=n*chunk/64,last=n*(chunk+1)/64;
            for(u32 j=0;j<words;j++) std::fill(raw.p+size_t(j)*n+first,raw.p+size_t(j)*n+last,0u);
            for(auto [slot,pos,width]:inputs){
                auto [type,reg,arg]=t.slots[slot];
                u64 mask=width==64?~0ull:(1ull<<width)-1;
                u32 shift=pos%32;
                auto column=raw.p+size_t(pos/32)*n;
                auto put=[&](u32 k,u64 a){
                    a&=mask;
                    column[k]|=u32(a<<shift);
                    if(shift+width>32) column[n+k]|=u32(a>>(32-shift));
                    if(shift+width>64) column[2*size_t(n)+k]|=u32(a>>(64-shift));
                };
                // The common columns copy straight from the instance lists.
                // Padding rows repeat the last live instance.
                if(t.kind==Code && fault.empty() &&
                   (type==Active || type==Clock || type==Register || type==Result)){
                    auto &group=trace.groups[t.id];
                    int live=group.time.size();
                    auto at=[&](u32 k){ return std::min(int(t.base+k),live-1); };
                    if(type==Active) for(u32 k=first;k<last;k++) put(k,int(t.base+k)<live);
                    else if(type==Clock) for(u32 k=first;k<last;k++) put(k,group.time[at(k)]);
                    else if(type==Register)
                        for(u32 k=first;k<last;k++) put(k,log.entry(group.snap[at(k)],reg));
                    else for(u32 k=first;k<last;k++) put(k,log.rows[group.time[at(k)]+reg].z);
                    continue;
                }
                for(u32 k=first;k<last;k++)
                    put(k,Row{l,trace,log,t,fault,int(k)}(t.slots[slot]));
            }
        });
        lap.emplace("pack.device");
        Batch b;
        b.run("rv_unpack",n/128*(1+slots.size()),1,1,128,{raw,layout,bits},{n});
        u32 first=0;
        for(auto &level:levels) if(!level.empty()) {
            b.run("rv_nodes",paired::ceildiv(pitch*level.size(),128),1,1,128,{ops,bits},
                  {pitch,first,u32(level.size())});
            first+=level.size();
        }
        b.run("rv_planes",paired::ceildiv(pitch*dst.n,128),1,1,128,{bits,dst,w,v},
              {pitch,u32(dst.n),h/32});
        b.run("rv_taps",n/128*aux.parts.size(),1,1,128,{bits,indices,*aux.data},{n});
        b.wait();
    }
    void pack(const Layout &l, const Trace &trace, const Log &log, const string &fault) {
        freq = trace.freq;
        vector<int> at{0};
        for (auto &t : s.tables) {
            auto &aux = taps.emplace_back();
            aux.live = t.kind == Code ? std::clamp(int(trace.groups[t.id].time.size()) - t.base, 0, t.count)
                                      : t.count;
            auto collect = [&](const Form &f) {
                for (auto &p : f.parts)
                    aux.parts.push_back(&p);
            };
            for (auto &p : t.ports)
                collect(p.value);
            for (auto &p : t.products) {
                collect(p.a);
                collect(p.b);
                collect(p.result);
            }
            aux.data = std::make_unique<Shared<u32>>(aux.parts.size() * t.lanes * K);
            aux.device = gpu && t.kind==Code && t.lanes>=32 && fault.empty() &&
                         t.c.nodes.size()*size_t(t.lanes)*K/8 < (512ull<<20);
            at.push_back(at.back() + (aux.device?0:t.lanes*K/64));
        }
        // Each worker owns disjoint 64-bit planes. Short tables also
        // transpose across columns, so a one-row tile still uses all lanes.
        par(std::min(256, at.back()), [&](int worker) {
            int width = std::min(256, at.back());
            vector<u64> bits;
            for (int tile = at.back() * worker / width; tile < at.back() * (worker + 1) / width; tile++) {
                int id = std::upper_bound(at.begin(), at.end(), tile) - at.begin() - 1;
                auto &t = s.tables[id];
                auto &aux = taps[id];
                int start = (tile - at[id]) * 64, h = t.lanes;
                bits.resize(t.c.nodes.size());
                bits[1] = ~0ull;
                u64 plane[64];
                int slot = -1;
                auto store = [&](u32 *ptr, int colbits, int offset, int j, u64 val) {
                    int dst = offset + j * h;
                    if (h >= 64) {
                        ((u64 *)ptr)[(start / h) * (colbits / 64) + (dst + start % h) / 64] = val;
                    } else {
                        for (int k = 0; k < 64; k += h)
                            ((u64 *)ptr)[((start + k) / h) * (colbits / 64) + dst / 64] |=
                                ((val >> k) & ((1ull << h) - 1)) << (dst % 64);
                    }
                };
                for (size_t i = 2; i < t.c.nodes.size(); ++i) {
                    auto n = t.c.nodes[i];
                    u64 a;
                    if (n.op == Circuit::Raw) {
                        if (slot != n.x) {
                            slot = n.x;
                            for (int k = 0; k < 64; k++) {
                                Row src{l, trace, log, t, fault, t.active ? start + k : std::min(start + k, t.count - 1)};
                                plane[k] = src(t.slots[slot]);
                            }
                            transpose(plane);
                        }
                        a = plane[n.y];
                    } else if (n.op == Circuit::Copy)
                        a = bits[n.x];
                    else if (n.op == Circuit::Carry)
                        a = (bits[n.x] & bits[n.y]) | ((bits[n.x] ^ bits[n.y]) & bits[n.z]);
                    else
                        a = bits[n.x] ^ bits[n.y];
                    bits[i] = a;
                    if (n.w >= 0)
                        store(w.p, s.m, t.woff, n.w, a);
                }
                for (int j = 0; j < int(t.c.cone.size()); j++)
                    store(v.p, s.n, t.voff, j, bits[t.c.cone[j]]);
                // Temporary 32-bit limbs are consumed by the field kernels.
                for (size_t j = 0; j < aux.parts.size(); j += 2) {
                    std::fill_n(plane, 64, 0);
                    for (int k = 0; k < 2 && j + k < aux.parts.size(); k++) {
                        auto &refs = aux.parts[j + k]->bits;
                        for (size_t b = 0; b < refs.size(); b++)
                            plane[32 * k + b] = bits[refs[b]];
                    }
                    transpose(plane);
                    for (int k = 0; k < 2 && j + k < aux.parts.size(); k++) {
                        u32 *dst = aux.data->p + (j + k) * h * K + start;
                        for (int b = 0; b < 64; b++)
                            dst[b] = u32(plane[b] >> (32 * k));
                    }
                }
            }
        });
        if(gpu) for(size_t i=0;i<s.tables.size();i++){
            auto &t=s.tables[i];
            if(taps[i].device) unpack(l,trace,log,fault,t,taps[i]);
#ifdef _WIN32
            else {
                w.b->stripes(s.m/8,t.woff/8,paired::ceildiv(t.c.w*t.lanes,64)*8);
                v.b->stripes(s.n/8,t.voff/8,paired::ceildiv(t.c.cone.size()*t.lanes,64)*8);
            }
#endif
        }
    }
#endif
};
} // namespace execution
