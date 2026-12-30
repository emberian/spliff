#pragma once
#include "tables.hpp"
#ifndef CHECK_ONLY
namespace rvhost {
#define RV_HOST
#include "replay.inc"
#undef RV_HOST
} // namespace rvhost
#endif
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
#ifdef RV_DISCRETE
    std::optional<Digest> frozen;
#endif
    Digest digest() const {
#ifdef RV_DISCRETE
        if (frozen) return *frozen;
#endif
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
            return index < int(group.live);
        index = std::min(index, int(group.live) - 1);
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
#ifdef RV_DISCRETE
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
    // Largest node workspace of one table that is evaluated on the device.
#ifdef RV_DISCRETE
    static constexpr size_t deviceNodeBytes = 2048ull << 20;
#else
    static constexpr size_t deviceNodeBytes = 512ull << 20;
#endif
    using Op4=array<u32,4>;
    // Raw inputs form one bit stream per instance, with no padding
    // between them. A slot record names at most 32 consecutive bits.
    struct Input {
        u32 slot, pos, width;
    };
    struct Stream {
        vector<Input> inputs;
        vector<Op4> slots, destinations;
        vector<vector<Op4>> levels;
        u32 words=0;
    };
    // Host-packed tables need only the input positions.
    Stream describe(const Table &t,const Aux &aux,bool inputsOnly=false) const {
        Stream st;
        st.levels.resize(1);
        u32 h=t.lanes,stream=0;
        if(inputsOnly){
            for(u32 i=2;i<t.c.nodes.size();i++){
                auto a=t.c.nodes[i];
                if(a.op!=Circuit::Raw) continue;
                if(a.y==0) st.inputs.push_back({u32(a.x),stream,0});
                require(!st.inputs.empty() && st.inputs.back().slot==u32(a.x) &&
                        st.inputs.back().width==u32(a.y) && a.y<64,"raw input order");
                st.inputs.back().width++;
                stream++;
            }
            st.words=(stream+31)/32;
            return st;
        }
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
            if(a.w>=0) st.destinations.push_back({i,(t.woff+a.w*h)/32,u32(s.m/32),0});
            if(a.op==Circuit::Raw){
                if(a.y==0) st.inputs.push_back({u32(a.x),stream,0});
                if(a.y%32==0) st.slots.push_back({stream,i,0,u32((t.woff+a.w*h)/32)});
                require(!st.inputs.empty() && st.inputs.back().slot==u32(a.x) &&
                        st.inputs.back().width==u32(a.y) && a.y<64,"raw input order");
                st.slots.back()[2]++;
                st.inputs.back().width++;
                stream++;
            } else if(used[i]||a.w>=0) {
                int d=depth[i]=1+std::max({depth[a.x],depth[a.y],depth[a.z]});
                if(d>=int(st.levels.size())) st.levels.resize(d+1);
                st.levels[d].push_back({u32(a.x),u32(a.y),a.op==Circuit::Carry?u32(a.z):~0u,i});
            }
        }
        for(u32 j=0;j<t.c.cone.size();j++)
            st.destinations.push_back({u32(t.c.cone[j]),(t.voff+j*h)/32,u32(s.n/32),1});
#ifdef RV_DISCRETE
        // Both output grids start cleared. Node zero is the constant
        // zero in every instance, including padded rows.
        // The CUDA unpacker writes contiguous raw inputs straight into W.
        std::erase_if(st.destinations, [&](const Op4 &op) {
            return op[0] == 0 || (!op[3] && t.c.nodes[op[0]].op == Circuit::Raw);
        });
#endif
        st.words=(stream+31)/32;
        return st;
    }
    // Host reference for the stream rows of one table, word-major.
    void rows(const Layout &l,const Trace &trace,const Log &log,const string &fault,const Table &t,
              const Stream &st,u32 *raw) const {
        u32 n=t.lanes*K;
        par(64,[&](int chunk){
            u32 first=n*chunk/64,last=n*(chunk+1)/64;
            for(u32 j=0;j<st.words;j++) std::fill(raw+size_t(j)*n+first,raw+size_t(j)*n+last,0u);
            for(auto [slot,pos,width]:st.inputs){
                auto [type,reg,arg]=t.slots[slot];
                u64 mask=width==64?~0ull:(1ull<<width)-1;
                u32 shift=pos%32;
                auto column=raw+size_t(pos/32)*n;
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
                    int live=group.live;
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
    }
    // Stream rows of several tables in one buffer. Device replay writes
    // them from execution checkpoints. The same core runs on the host.
    struct Resident {
        std::unique_ptr<Shared<u32>> raw;
        vector<size_t> offset;
        explicit operator bool() const { return bool(raw); }
    };
    static bool replayable(Source type){
        return type==Active || type==Clock || type==Register || type==Result || type==ByteCarry ||
               type==Before || type==Gap || type==Quotient || type==Remainder || type==Low || type==High ||
               type==Column || type==ShiftParts || type==AndParts;
    }
    Resident replay(const Layout &l,const Trace &trace,const Log &log,const vector<Stream> &streams,
                    const vector<bool> &include,bool device) const {
        static_assert(RV_SRC_ACTIVE==Active && RV_SRC_CLOCK==Clock && RV_SRC_REGISTER==Register &&
                      RV_SRC_RESULT==Result && RV_SRC_BYTECARRY==ByteCarry && RV_SRC_BEFORE==Before &&
                      RV_SRC_GAP==Gap && RV_SRC_QUOTIENT==Quotient && RV_SRC_REMAINDER==Remainder &&
                      RV_SRC_LOW==Low && RV_SRC_HIGH==High && RV_SRC_COLUMN==Column &&
                      RV_SRC_SHIFTPARTS==ShiftParts && RV_SRC_ANDPARTS==AndParts && RV_RUN==maxRun);
        Resident out;
        u32 groups=trace.groups.size();
        size_t lo=log.decoded.size(),hi=0;
        for(size_t i=0;i<log.decoded.size();i++) if(log.decoded[i].op!=INVALID){
            lo=std::min(lo,i);
            hi=i+1;
        }
        if(lo>=hi || hi-lo>(1u<<22) || log.cuts.empty() || l.st.count>=0xfffffff0u) return out;
        // Tables of a run share its circuit, so one input list serves them all.
        vector<Op4> head(1+2*groups),tables,emits;
        vector<int> source(s.tables.size(),-1);
        out.offset.assign(s.tables.size(),0);
        size_t total=0;
        for(u32 g=0;g<groups;g++){
            head[1+2*g]={l.runs[g].length,u32(emits.size()),0,u32(tables.size())};
            int last=-1;
            for(size_t i=0;i<s.tables.size();i++){
                auto &t=s.tables[i];
                if(t.kind!=Code || u32(t.id)!=g) continue;
                int live=trace.groups[g].live;
                if(live-1>=t.base && live-1<t.base+t.count) last=int(i);
                if(!include[i]) continue;
                if(!head[1+2*g][2]) for(auto [slot,pos,width]:streams[i].inputs){
                    auto [type,index,arg]=t.slots[slot];
                    if(!replayable(type)) return out;
                    emits.push_back({u32(type),u32(index),u32(arg),width});
                    head[1+2*g][2]++;
                }
                u32 n=t.lanes*K;
                if(total+size_t(n)*streams[i].words>0xffffffffu) return out;
                tables.push_back({u32(t.base),u32(t.count),u32(total),n});
                out.offset[i]=total;
                total+=size_t(n)*streams[i].words;
                head[2+2*g][0]++;
            }
            // Padding rows copy the last live instance, which must be listed too.
            for(size_t i=0;i<s.tables.size();i++)
                if(include[i] && s.tables[i].kind==Code && u32(s.tables[i].id)==g){
                    if(last<0 || !include[last]) return out;
                    source[i]=last;
                }
        }
        if(!total) return out;
        head[0]={1,u32(1+2*groups),u32(1+2*groups+tables.size()),u32(lo)};
        Shared<Op4> plan(head.size()+tables.size()+emits.size()),code(hi-lo);
        std::copy(head.begin(),head.end(),plan.p);
        std::copy(tables.begin(),tables.end(),plan.p+head.size());
        std::copy(emits.begin(),emits.end(),plan.p+head.size()+tables.size());
        for(size_t i=lo;i<hi;i++){
            auto &d=log.decoded[i];
            int g=log.index[i];
            code[i-lo]={u32(d.op)|d.rd<<8|d.rs1<<16|d.rs2<<24,u32(d.imm),u32(d.imm>>32),
                        g<0?~0u:trace.rank[g]};
        }
        u32 count=log.cuts.size();
        Shared<Op4> slices(2*size_t(count));
        Shared<u32> counts(size_t(count)*groups),memlog(std::max<size_t>(1,3*log.memoryCount())),error(1);
        Shared<u64> state(size_t(count)*32+1);
        std::fill_n(counts.p,counts.n,0u);
        error[0]=0;
        for(u32 j=0;j<count;j++){
            auto &cut=log.cuts[j];
            slices[2*j]={cut.time,j+1<count?log.cuts[j+1].time:u32(l.st.count),cut.rom,cut.mem};
            slices[2*j+1]={};
            std::copy(cut.reg.begin(),cut.reg.end(),state.p+size_t(j)*32);
            for(size_t g=0;g<cut.counts.size();g++) counts[size_t(j)*groups+trace.rank[g]]=cut.counts[g];
        }
        state[size_t(count)*32]=l.im.origin;
        const u32 *events = memlog.p;
        if (log.cutsOnly && log.events.size()) {
            events = log.events.data();
            if (device) {
#ifdef RV_DISCRETE
                memlog.b->prepare(false);
                Span::scope = "rv_replay";
                memlog.b->stage(events);
                Span::scope = "host";
#else
                std::copy_n(events, memlog.n, memlog.p);
#endif
            }
        } else if (!log.cutsOnly) par(64,[&](int chunk){
            for(size_t j=log.memory.size()*chunk/64;j<log.memory.size()*(chunk+1)/64;j++){
                auto &a=log.memory[j];
                memlog[3*j]=u32(a.before);
                memlog[3*j+1]=u32(a.before>>32);
                memlog[3*j+2]=a.gap;
            }
        });
        Op4 cfg{count,groups,log.tailTime,log.tailTime==~0u?0:trace.rank[log.tailGroup]};
        out.raw=std::make_unique<Shared<u32>>(total);
        auto &raw=*out.raw;
        auto padding=[&](size_t i){
            // {rows, stream offset, first padding row, words} and the source row.
            auto &t=s.tables[i];
            auto &from=s.tables[source[i]];
            int live=trace.groups[t.id].live;
            u32 position=0,mask=0;
            for(auto [slot,pos,width]:streams[i].inputs)
                if(t.slots[slot].type==Active){
                    position=pos/32;
                    mask=1u<<(pos%32);
                }
            return std::pair{Op4{u32(t.lanes*K),u32(out.offset[i]),u32(std::clamp(live-t.base,0,t.count)),
                                 streams[i].words},
                             array<Op4,2>{Op4{u32(out.offset[source[i]]),u32(from.lanes*K),
                                              u32(live-1-from.base),position},Op4{mask,0,0,0}}};
        };
        if(device){
            Batch b;
            b.run("rv_replay",paired::ceildiv(count,128),1,1,128,
                  {code,plan,slices,counts,state,memlog,raw,error},cfg);
            vector<std::unique_ptr<Shared<Op4>>> sources;
            for(size_t i=0;i<s.tables.size();i++) if(source[i]>=0){
                auto [shape,from]=padding(i);
                if(shape[2]>=shape[0]) continue;
                auto &buffer=sources.emplace_back(std::make_unique<Shared<Op4>>(2));
                (*buffer)[0]=from[0];
                (*buffer)[1]=from[1];
                b.run("rv_padrows",paired::ceildiv(size_t(shape[0])*shape[3],128),1,1,128,{*buffer,raw},shape);
            }
            b.wait();
        } else {
            std::fill_n(raw.p,raw.n,0u);
            rvhost::RvQuad c{cfg[0],cfg[1],cfg[2],cfg[3]};
            par(count,[&](int j){
                // Short, host-packed runs often occur only at startup or in
                // the final slice. Skip every slice with no requested output.
                auto &before = log.cuts[j].counts;
                auto &after = u32(j + 1) < count ? log.cuts[j + 1].counts : log.count;
                bool needed = false;
                for (size_t g = 0; g < after.size(); ++g)
                    if (head[2 + 2 * trace.rank[g]][0] && after[g] != (g < before.size() ? before[g] : 0))
                        needed = true;
                if (!needed) return;
                rvhost::rv_slice(j,(const rvhost::RvQuad *)code.p,(const rvhost::RvQuad *)plan.p,
                                 (const rvhost::RvQuad *)slices.p,counts.p,(const rvhost::RvU *)state.p,
                                 events,raw.p,error.p,c);
            });
            for(size_t i=0;i<s.tables.size();i++) if(source[i]>=0){
                auto [shape,from]=padding(i);
                for(u32 word=0;word<shape[3];word++)
                    for(u32 row=shape[2];row<shape[0];row++){
                        u32 v=raw[from[0][0]+size_t(word)*from[0][1]+from[0][2]];
                        if(word==from[0][3]) v&=~from[1][0];
                        raw[shape[1]+size_t(word)*shape[0]+row]=v;
                    }
            }
        }
        require(!error[0],"replay run table");
        return out;
    }
    // Compare a replayed stream with the host reference rows.
    void compare(const Layout &l,const Trace &trace,const Log &log,const vector<Stream> &streams,
                 const vector<bool> &include,Resident &r,const char *what) const {
        require(bool(r),"replay unavailable");
#ifdef RV_DISCRETE
        if(r.raw->b->device) r.raw->b->copy(0,r.raw->size());
#endif
        for(size_t i=0;i<s.tables.size();i++) if(include[i]){
            auto &t=s.tables[i];
            size_t n=size_t(t.lanes)*K*streams[i].words;
            vector<u32> expect(n);
            rows(l,trace,log,"",t,streams[i],expect.data());
            for(size_t j=0;j<n;j++) if(expect[j]!=r.raw->p[r.offset[i]+j]){
                fprintf(stderr,"replay %s: run %d base %d row %zu word %zu expected %08x found %08x\n",what,
                        t.id,t.base,j%(size_t(t.lanes)*K),j/(size_t(t.lanes)*K),expect[j],
                        r.raw->p[r.offset[i]+j]);
                throw std::runtime_error("replay mismatch");
            }
        }
    }
    void unpack(const Layout &l,const Trace &trace,const Log &log,const string &fault,
                const Table &t,Aux &aux,const Stream &st,Shared<u32> *resident,size_t offset){
        u32 h=t.lanes,n=h*K,pitch=n/32;
        vector<Op4> program;
        for(auto &level:st.levels) program.insert(program.end(),level.begin(),level.end());
        std::unique_ptr<Shared<u32>> local;
        std::optional<Span> lap;
        if(!resident){
            lap.emplace("pack.rows");
            local=std::make_unique<Shared<u32>>(size_t(n)*st.words,true);
            rows(l,trace,log,fault,t,st,local->p);
            resident=local.get();
            offset=0;
        }
        lap.emplace("pack.device");
        Shared<u32> bits(pitch*t.c.nodes.size()), indices(32*aux.parts.size());
        Shared<Op4> layout(st.slots.size()), dst(st.destinations.size()), ops(std::max<size_t>(1,program.size()));
        std::copy(st.slots.begin(),st.slots.end(),layout.p);
        std::copy(st.destinations.begin(),st.destinations.end(),dst.p);
        std::copy(program.begin(),program.end(),ops.p);
        std::fill_n(indices.p,indices.n,0);
        for(size_t j=0;j<aux.parts.size();j++) {
            auto &v=aux.parts[j]->bits;
            std::copy(v.begin(),v.end(),indices.p+32*j);
        }
        Batch b;
#ifdef RV_DISCRETE
        b.run("rv_unpack", n/128*(1+st.slots.size()), 1, 1, 128, {*resident,layout,bits,w},
              {n,u32(offset),h/32,u32(s.m/32)});
#else
        b.run("rv_unpack",n/128*(1+st.slots.size()),1,1,128,{*resident,layout,bits},{n,u32(offset)});
#endif
        u32 first=0;
        for(auto &level:st.levels) if(!level.empty()) {
            b.run("rv_nodes",paired::ceildiv(pitch*level.size(),128),1,1,128,{ops,bits},
                  {pitch,first,u32(level.size())});
            first+=level.size();
        }
        if (dst.n)
            b.run("rv_planes",paired::ceildiv(pitch*dst.n,128),1,1,128,{bits,dst,w,v},
                  {pitch,u32(dst.n),h/32});
        b.run("rv_taps",n/128*aux.parts.size(),1,1,128,{bits,indices,*aux.data},{n});
        b.wait();
    }
    void pack(const Layout &l, const Trace &trace, const Log &log, const string &fault) {
        std::optional<Span> lap;
        lap.emplace("pack.plan");
        freq = trace.freq;
        vector<int> at{0};
        for (auto &t : s.tables) {
            auto &aux = taps.emplace_back();
            aux.live = t.kind == Code ? std::clamp(int(trace.groups[t.id].live) - t.base, 0, t.count)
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
                         t.c.nodes.size()*size_t(t.lanes)*K/8 < deviceNodeBytes;
            at.push_back(at.back() + (aux.device?0:t.lanes*K/64));
        }
        lap.emplace("pack.streams");
        // RV_REPLAY=host keeps the uploaded rows. RV_REPLAY=check also
        // compares every replayed stream with the host reference.
        const char *mode=getenv("RV_REPLAY");
        bool check=mode&&!strcmp(mode,"check"),uploaded=mode&&!strcmp(mode,"host");
#ifdef RV_DISCRETE
        static vector<Stream> streams;
        static std::optional<Digest> compiled;
        bool cached = log.cutsOnly && s.frozen && s.frozen == compiled;
        if (!cached) {
            streams.clear();
            streams.resize(s.tables.size());
            compiled = log.cutsOnly ? s.frozen : std::nullopt;
        }
#else
        vector<Stream> streams(s.tables.size());
        constexpr bool cached = false;
#endif
        vector<bool> onDevice(s.tables.size()),code(s.tables.size()),onHost(s.tables.size());
        size_t hostInputs=0;
        for(size_t i=0;i<s.tables.size();i++){
            onDevice[i]=gpu&&taps[i].device;
            code[i]=s.tables[i].kind==Code;
            onHost[i]=code[i]&&!onDevice[i];
            if(onHost[i]) hostInputs+=s.tables[i].slots.size()*size_t(s.tables[i].lanes)*K;
        }
        // All tiles of a run need access to its last live instance for padding.
        if (log.cutsOnly) {
            vector<bool> shortRun(trace.groups.size());
            for (size_t i=0; i<s.tables.size(); ++i)
                if (onHost[i]) shortRun[s.tables[i].id]=true;
            for (size_t i=0; i<s.tables.size(); ++i)
                if (onDevice[i] && shortRun[s.tables[i].id]) {
                    onHost[i]=true;
                    onDevice[i]=false;
                    taps[i].device=false;
                }
            for (size_t i=0; i<s.tables.size(); ++i)
                at[i+1]=at[i]+(onDevice[i]?0:s.tables[i].lanes*K/64);
        }
        bool replayHost=fault.empty()&&!uploaded&&(log.cutsOnly ? hostInputs!=0 : hostInputs>=(1u<<15));
        if (!cached)
            for(size_t i=0;i<s.tables.size();i++)
                if(onDevice[i]||(code[i]&&(check||replayHost))) streams[i]=describe(s.tables[i],taps[i],!onDevice[i]);
        if(check&&fault.empty()){
            auto host=replay(l,trace,log,streams,code,false);
            compare(l,trace,log,streams,code,host,"host");
        }
        // Queue long runs first. On CUDA their work overlaps the short
        // tables and boundary data produced below on the host.
        Resident resident;
        bool queued = false;
        if(gpu&&fault.empty()&&!uploaded&&std::count(onDevice.begin(),onDevice.end(),true)){
            Span lap("pack.replay");
            resident=replay(l,trace,log,streams,onDevice,true);
            require(!log.cutsOnly || bool(resident), "device replay unavailable");
            if(check&&resident) compare(l,trace,log,streams,onDevice,resident,"device");
#ifdef RV_DISCRETE
            // Device tables and host stripes have disjoint word ranges.
            // Queue unpack and plane evaluation while the CPU fills the rest.
            if (log.cutsOnly && resident) {
                for (size_t i=0;i<s.tables.size();i++)
                    if (onDevice[i])
                        unpack(l,trace,log,fault,s.tables[i],taps[i],streams[i],resident.raw.get(),resident.offset[i]);
                queued = true;
            }
#endif
        }
        // Tables packed on the host read their inputs from a host replay
        // once there are enough of them to repay the pass over the trace.
        Resident hosted;
        if(replayHost){
            Span lap("pack.host_replay");
            hosted=replay(l,trace,log,streams,onHost,false);
            require(!log.cutsOnly || bool(hosted), "host replay unavailable");
        }
        Span::mark("pack.host_inputs", hostInputs);
        lap.emplace("pack.host");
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
                // A one-lane table puts each of the 64 rows in its own
                    // column. Collect its wires and write them a word at a time.
                bool single = h == 1 && t.woff % 64 == 0 && t.voff % 64 == 0;
                auto flush = [&](u32 *ptr, int colbits, int offset, vector<u64> &values) {
                    values.resize((values.size() + 63) & ~size_t(63));
                    for (size_t b = 0; b < values.size(); b += 64) {
                        transpose(values.data() + b);
                        for (int k = 0; k < 64; k++)
                            ((u64 *)ptr)[size_t(start + k) * (colbits / 64) + (offset + b) / 64] |= values[b + k];
                    }
                };
                vector<u64> wires(single ? t.c.w : 0), cone(single ? t.c.cone.size() : 0);
                for (size_t i = 2; i < t.c.nodes.size(); ++i) {
                    auto n = t.c.nodes[i];
                    u64 a;
                    if (n.op == Circuit::Raw) {
                        if (slot != n.x) {
                            slot = n.x;
                            if (hosted && onHost[id] && t.active) {
                                // Inputs appear in slot order in the stream.
                                auto [which, pos, width] = streams[id].inputs[slot];
                                require(which == u32(slot), "stream input order");
                                auto raw = hosted.raw->p + hosted.offset[id];
                                size_t rows = size_t(h) * K, word = pos / 32;
                                u32 shift = pos % 32;
                                u64 mask = width == 64 ? ~0ull : (1ull << width) - 1;
                                for (int k = 0; k < 64; k++) {
                                    size_t row = start + k;
                                    u64 v = raw[word * rows + row] >> shift;
                                    if (shift + width > 32)
                                        v |= u64(raw[(word + 1) * rows + row]) << (32 - shift);
                                    if (shift + width > 64)
                                        v |= u64(raw[(word + 2) * rows + row]) << (64 - shift);
                                    plane[k] = v & mask;
                                }
                            } else
                                for (int k = 0; k < 64; k++) {
                                    Row src{l, trace, log, t, fault,
                                            t.active ? start + k : std::min(start + k, t.count - 1)};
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
                    if (n.w >= 0) {
                        if (single)
                            wires[n.w] = a;
                        else
                            store(w.p, s.m, t.woff, n.w, a);
                    }
                }
                for (int j = 0; j < int(t.c.cone.size()); j++) {
                    if (single)
                        cone[j] = bits[t.c.cone[j]];
                    else
                        store(v.p, s.n, t.voff, j, bits[t.c.cone[j]]);
                }
                if (single) {
                    flush(w.p, s.m, t.woff, wires);
                    flush(v.p, s.n, t.voff, cone);
                }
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
        lap.emplace("pack.rest");
        if(gpu) for(size_t i=0;i<s.tables.size();i++){
            auto &t=s.tables[i];
            if(taps[i].device) {
                if (!queued)
                    unpack(l,trace,log,fault,t,taps[i],streams[i],resident?resident.raw.get():nullptr,resident.offset.empty()?0:resident.offset[i]);
            }
#ifdef RV_DISCRETE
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
