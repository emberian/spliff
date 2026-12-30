layout(push_constant) uniform Params {
    uint mode, wires, columns, pack, count, skip, steps, hints;
    uint planes, packedW, selectV, rowsV, packedV, width, hintWords, invalid, chunks, numChunks, selectors;
} p;
uint columnWords() { return ((p.wires+255)/256)*8; }
uint maj(uint x,uint y,uint z) { return (x&y)^((x^y)&z); }
