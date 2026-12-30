layout(push_constant) uniform Params {
    uint mode, wires, columns, pack, count, code, steps, hints;
    uint planes, packedW, selectV, rowsV, packedV, width, hintWords, invalid, chunks, numChunks, selectors;
} p;
