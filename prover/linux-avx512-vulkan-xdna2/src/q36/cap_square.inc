        // The autocorrelation and all its powers are invariant under
        // X -> 1/X. Compute 32 coefficients, use the negative reflection
        // for the rest, and pair the products in each convolution.
        // Before the last square each coefficient fits in a signed limb
        // since (64 * ColumnOp)^4 < 2^63.
        i64 a[64];
        for (int i = 0; i < 64; ++i)
            a[i] = i64(g[i]);
        for (int k = 0; k < 32; k++) {
            i128 sum = 0;
            for (int i = 0; 2 * i < k; i++)
                sum += i128(a[i]) * a[k - i];
            for (int i = k + 1; 2 * i < 64 + k; i++)
                sum -= i128(a[i]) * a[64 + k - i];
            sum *= 2;
            if (!(k & 1))
                sum += i128(a[k / 2]) * a[k / 2] - i128(a[32 + k / 2]) * a[32 + k / 2];
            g[k] = sum;
            if (k)
                g[64 - k] = -sum;
        }
        g[32] = 0;
