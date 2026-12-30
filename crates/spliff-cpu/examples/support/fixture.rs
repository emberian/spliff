//! Public AES-128 test-vector key 00..0f. Only a repeatable benchmark
//! fixture, independent of the protocol's BLAKE3 transcript.
#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
const KEYS: [u128; 11] = [
    0x000102030405060708090a0b0c0d0e0f,
    0xd6aa74fdd2af72fadaa678f1d6ab76fe,
    0xb692cf0b643dbdf1be9bc5006830b3fe,
    0xb6ff744ed2c2c9bf6c590cbf0469bf41,
    0x47f7f7bc95353e03f96c32bcfd058dfd,
    0x3caaa3e8a99f9deb50f3af57adf622aa,
    0x5e390f7df7a69296a7553dc10aa31f6b,
    0x14f9701ae35fe28c440adf4d4ea9c026,
    0x47438735a41c65b9e016baf4aebf7ad2,
    0x549932d1f08557681093ed9cbe2c974e,
    0x13111d7fe3944a17f307a78b4d2b30c5,
];

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon,aes")]
unsafe fn arm(x: u128) -> u128 {
    use std::arch::aarch64::*;
    let key = |r: usize| vreinterpretq_u8_p128(KEYS[r].to_be());
    let mut state = vreinterpretq_u8_p128(x);
    for r in 0..9 {
        state = vaesmcq_u8(vaeseq_u8(state, key(r)));
    }
    vreinterpretq_p128_u8(veorq_u8(vaeseq_u8(state, key(9)), key(10)))
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "aes")]
unsafe fn x86(x: u128) -> u128 {
    use std::arch::x86_64::*;
    let key = |r: usize| std::mem::transmute::<u128, __m128i>(KEYS[r].to_be());
    let mut state = _mm_xor_si128(std::mem::transmute::<u128, __m128i>(x), key(0));
    for r in 1..10 {
        state = _mm_aesenc_si128(state, key(r));
    }
    std::mem::transmute::<__m128i, u128>(_mm_aesenclast_si128(state, key(10)))
}

pub fn block(x: u128) -> u128 {
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    let _ = x;
    #[cfg(target_arch = "x86_64")]
    if is_x86_feature_detected!("aes") {
        return unsafe { x86(x) };
    }
    #[cfg(target_arch = "aarch64")]
    if std::arch::is_aarch64_feature_detected!("aes")
        && std::arch::is_aarch64_feature_detected!("neon")
    {
        return unsafe { arm(x) };
    }
    panic!("this benchmark's public counter stream needs hardware AES");
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
#[test]
fn known_answer() {
    let x = 0x00112233445566778899aabbccddeeffu128;
    assert_eq!(block(x.to_be()).to_be(), 0x69c4e0d86a7b0430d8cdb78070b4c55a);
}
