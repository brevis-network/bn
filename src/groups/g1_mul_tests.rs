//! `AffineG1 * Fr` against `G1 * Fr`, which doubles and adds one bit at a time in Jacobian
//! coordinates; against known answers for `ECMUL`; and the curve operations it takes.
//!
//! In a debug build `AffineG1::double_in_place` and `add_in_place` assert that no step meets the
//! point at infinity or an equal or opposite pair, so these tests also check the argument of
//! `g1_mul_windowed` that lets the zkVM's multiplication skip those checks.

use super::{AffineG1, G1_CURVE_OPS};
use crate::arith::U256;
use crate::fields::{FieldElement, Fr};
use core::convert::TryInto;
use rand::{rngs::StdRng, Rng, SeedableRng};

/// `k·p`, one bit at a time in Jacobian coordinates.
fn reference(p: AffineG1, k: Fr) -> AffineG1 {
    (p.to_jacobian() * k)
        .to_affine()
        .unwrap_or_else(AffineG1::zero)
}

/// `p * k`, and the doublings and additions it made.
fn counted(p: AffineG1, k: Fr) -> (AffineG1, (usize, usize)) {
    G1_CURVE_OPS.with(|ops| ops.set((0, 0)));
    let q = p * k;
    (q, G1_CURVE_OPS.with(|ops| ops.get()))
}

/// The value with these big-endian hex digits.
fn u256(hex: &str) -> U256 {
    let mut bytes = [0u8; 32];
    for (n, c) in hex.bytes().rev().enumerate() {
        let v = (c as char).to_digit(16).expect("a hex digit") as u8;
        bytes[31 - n / 2] |= v << (4 * (n % 2));
    }
    U256::from_slice(&bytes).unwrap()
}

/// The scalar with these big-endian hex digits, reduced mod r.
fn scalar(hex: &str) -> Fr {
    Fr::new_mul_factor(u256(hex))
}

/// A random point of G1, other than the point at infinity.
fn random_point<R: Rng>(rng: &mut R) -> AffineG1 {
    (AffineG1::one().to_jacobian() * Fr::random(rng))
        .to_affine()
        .expect("a random multiple of the generator")
}

fn rng() -> StdRng {
    StdRng::from_seed([7; 32])
}

#[test]
fn edge_scalars() {
    let rng = &mut rng();
    let scalars = [
        "1",
        "2",
        "3",
        "f",
        "10",
        "11",
        "1f",
        "ff",
        "100",
        "101",
        "ffffffff",
        "100000000",
        "10000000f",
        "1ffffffff",
        "fffffffff",
        "ffffffffffffffffffffffffffffffff",
        "100000000000000000000000000000000",
        "100000000000000000000000000000001",
        "f0f0f0f0f0f0f0f0f0f0f0f0f0f0f0f0f0f0f0f0f0f0f0f0f0f0f0f0f0f0f0f",
        "1111111111111111111111111111111111111111111111111111111111111111",
        "2000000000000000000000000000000000000000000000000000000000000000",
        "2000000000000000000000000000000000000000000000000000000000000001",
        "25f8c89ea3437f44f8fc8b6bfbb6312074dc6f983809a5e809ff4e1d076dd585",
        // r - 16, r - 2, r - 1, r, r + 1, 2^256 - 1
        "30644e72e131a029b85045b68181585d2833e84879b9709143e1f593effffff1",
        "30644e72e131a029b85045b68181585d2833e84879b9709143e1f593efffffff",
        "30644e72e131a029b85045b68181585d2833e84879b9709143e1f593f0000000",
        "30644e72e131a029b85045b68181585d2833e84879b9709143e1f593f0000001",
        "30644e72e131a029b85045b68181585d2833e84879b9709143e1f593f0000002",
        "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff",
    ];
    let points = [AffineG1::one(), random_point(rng), random_point(rng)];
    for p in points {
        for s in scalars {
            let k = scalar(s);
            assert_eq!(p * k, reference(p, k), "scalar {}", s);
        }
    }
}

#[test]
fn random_points_and_scalars() {
    let rng = &mut rng();
    for _ in 0..100 {
        let p = random_point(rng);
        let k = Fr::random(rng);
        assert_eq!(p * k, reference(p, k));

        // A shorter scalar, sometimes short enough to be read one bit at a time.
        let mut short = U256::from(Fr::random(rng));
        let length = rng.gen_range(1..=64);
        for bit in length..256 {
            short.set_bit(bit, false);
        }
        let k = Fr::new_mul_factor(short);
        assert_eq!(p * k, reference(p, k));
    }
}

#[test]
fn zero_infinity_and_unreduced_scalars() {
    let rng = &mut rng();
    let p = random_point(rng);
    assert_eq!(p * Fr::zero(), AffineG1::zero());
    assert_eq!(AffineG1::zero() * Fr::random(rng), AffineG1::zero());
    assert_eq!(p * Fr::one(), p);
    assert_eq!(p * (-Fr::one()), -p);

    // `set_bit` can leave an `Fr` at or above r. The multiplication reduces it.
    let r = Fr::modulus();
    assert_eq!(p * Fr(r), AffineG1::zero());
    let mut above = r;
    above.set_bit(0, false);
    above.set_bit(255, true);
    assert_eq!(p * Fr(above), reference(p, Fr::new_mul_factor(above)));
    let all_ones = u256("ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff");
    assert_eq!(p * Fr(all_ones), reference(p, Fr::new_mul_factor(all_ones)));
}

#[test]
fn curve_operations() {
    let p = random_point(&mut rng());
    // (scalar, doublings, additions). Up to 32 bits a scalar is read one bit at a time; beyond,
    // in 4-bit digits, with a table of multiples built up to the largest digit read so far.
    let cases = [
        ("1", 0, 0),
        ("2", 1, 0),
        ("f", 3, 3),
        ("ffffffff", 31, 31),
        ("100000000", 32, 0),
        ("10000000f", 33, 14),
        // The 30M `bn128_mul` fixture's scalar, 2^256 - 1, reduces to 252 bits with 144 set: one
        // bit at a time, 251 doublings and 143 additions.
        (
            "ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff",
            249,
            72,
        ),
        (
            "25f8c89ea3437f44f8fc8b6bfbb6312074dc6f983809a5e809ff4e1d076dd585",
            253,
            72,
        ),
        (
            "30644e72e131a029b85045b68181585d2833e84879b9709143e1f593f0000000",
            253,
            65,
        ),
    ];
    for (s, doublings, additions) in cases {
        let k = scalar(s);
        let (q, ops) = counted(p, k);
        assert_eq!(q, reference(p, k), "scalar {}", s);
        assert_eq!(ops, (doublings, additions), "scalar {}", s);
    }
}

/// `ECMUL` as the SDK runs it: the point decoded (all zeros for the point at infinity), the
/// scalar reduced mod r, and the result encoded.
fn ecmul(input: &[u8; 96]) -> [u8; 64] {
    use crate::{AffineG1, Fq, Fr};

    let mut out = [0u8; 64];
    if input[..64].iter().all(|&b| b == 0) {
        return out;
    }
    let p = AffineG1::new(
        Fq::from_slice(&input[..32]).unwrap(),
        Fq::from_slice(&input[32..64]).unwrap(),
    )
    .expect("a point on the curve");
    let s = Fr::from_bytes_be_mod_order(&input[64..]).unwrap();
    if s.is_zero() {
        return out;
    }
    let q = p * s;
    q.x().to_big_endian(&mut out[..32]).unwrap();
    q.y().to_big_endian(&mut out[32..]).unwrap();
    out
}

#[test]
fn ecmul_known_answers() {
    use rustc_hex::FromHex;

    for (name, input, expected) in ECMUL_VECTORS {
        let input: alloc::vec::Vec<u8> = input.from_hex().unwrap();
        let expected: alloc::vec::Vec<u8> = expected.from_hex().unwrap();
        let output = ecmul(&input.try_into().unwrap());
        assert_eq!(&output[..], &expected[..], "{}", name);
    }
}

/// `(name, input, output)`: go-ethereum's `bn256ScalarMul.json`, each input padded or cut to 96
/// bytes as the precompile reads it, and the inputs of the 30M `bn128_mul` fixtures of
/// tests-zkevm-benchmark v21.0.7, with outputs from an independent Python implementation that
/// reproduces go-ethereum's.
const ECMUL_VECTORS: [(&str, &str, &str); 24] = [
    (
        "geth chfast1",
        "2bd3e6d0f3b142924f5ca7b49ce5b9d54c4703d7ae5648e61d02268b1a0a9fb721611ce0a6af85915e2f1d70300909ce2e49dfad4a4619c8390cae66cefdb20400000000000000000000000000000000000000000000000011138ce750fa15c2",
        "070a8d6a982153cae4be29d434e8faef8a47b274a053f5a4ee2a6c9c13c31e5c031b8ce914eba3a9ffb989f9cdd5b0f01943074bf4f0f315690ec3cec6981afc",
    ),
    (
        "geth chfast2",
        "070a8d6a982153cae4be29d434e8faef8a47b274a053f5a4ee2a6c9c13c31e5c031b8ce914eba3a9ffb989f9cdd5b0f01943074bf4f0f315690ec3cec6981afc30644e72e131a029b85045b68181585d97816a916871ca8d3c208c16d87cfd46",
        "025a6f4181d2b4ea8b724290ffb40156eb0adb514c688556eb79cdea0752c2bb2eff3f31dea215f1eb86023a133a996eb6300b44da664d64251d05381bb8a02e",
    ),
    (
        "geth chfast3",
        "025a6f4181d2b4ea8b724290ffb40156eb0adb514c688556eb79cdea0752c2bb2eff3f31dea215f1eb86023a133a996eb6300b44da664d64251d05381bb8a02e183227397098d014dc2822db40c0ac2ecbc0b548b438e5469e10460b6c3e7ea3",
        "14789d0d4a730b354403b5fac948113739e276c23e0258d8596ee72f9cd9d3230af18a63153e0ec25ff9f2951dd3fa90ed0197bfef6e2a1a62b5095b9d2b4a27",
    ),
    (
        "geth cdetrio1",
        "1a87b0584ce92f4593d161480614f2989035225609f08058ccfa3d0f940febe31a2f3c951f6dadcc7ee9007dff81504b0fcd6d7cf59996efdc33d92bf7f9f8f6ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff",
        "2cde5879ba6f13c0b5aa4ef627f159a3347df9722efce88a9afbb20b763b4c411aa7e43076f6aee272755a7f9b84832e71559ba0d2e0b17d5f9f01755e5b0d11",
    ),
    (
        "geth cdetrio2",
        "1a87b0584ce92f4593d161480614f2989035225609f08058ccfa3d0f940febe31a2f3c951f6dadcc7ee9007dff81504b0fcd6d7cf59996efdc33d92bf7f9f8f630644e72e131a029b85045b68181585d2833e84879b9709143e1f593f0000000",
        "1a87b0584ce92f4593d161480614f2989035225609f08058ccfa3d0f940febe3163511ddc1c3f25d396745388200081287b3fd1472d8339d5fecb2eae0830451",
    ),
    (
        "geth cdetrio3",
        "1a87b0584ce92f4593d161480614f2989035225609f08058ccfa3d0f940febe31a2f3c951f6dadcc7ee9007dff81504b0fcd6d7cf59996efdc33d92bf7f9f8f60000000000000000000000000000000100000000000000000000000000000000",
        "1051acb0700ec6d42a88215852d582efbaef31529b6fcbc3277b5c1b300f5cf0135b2394bb45ab04b8bd7611bd2dfe1de6a4e6e2ccea1ea1955f577cd66af85b",
    ),
    (
        "geth cdetrio4",
        "1a87b0584ce92f4593d161480614f2989035225609f08058ccfa3d0f940febe31a2f3c951f6dadcc7ee9007dff81504b0fcd6d7cf59996efdc33d92bf7f9f8f60000000000000000000000000000000000000000000000000000000000000009",
        "1dbad7d39dbc56379f78fac1bca147dc8e66de1b9d183c7b167351bfe0aeab742cd757d51289cd8dbd0acf9e673ad67d0f0a89f912af47ed1be53664f5692575",
    ),
    (
        "geth cdetrio5",
        "1a87b0584ce92f4593d161480614f2989035225609f08058ccfa3d0f940febe31a2f3c951f6dadcc7ee9007dff81504b0fcd6d7cf59996efdc33d92bf7f9f8f60000000000000000000000000000000000000000000000000000000000000001",
        "1a87b0584ce92f4593d161480614f2989035225609f08058ccfa3d0f940febe31a2f3c951f6dadcc7ee9007dff81504b0fcd6d7cf59996efdc33d92bf7f9f8f6",
    ),
    (
        "geth cdetrio6",
        "17c139df0efee0f766bc0204762b774362e4ded88953a39ce849a8a7fa163fa901e0559bacb160664764a357af8a9fe70baa9258e0b959273ffc5718c6d4cc7cffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff",
        "29e587aadd7c06722aabba753017c093f70ba7eb1f1c0104ec0564e7e3e21f6022b1143f6a41008e7755c71c3d00b6b915d386de21783ef590486d8afa8453b1",
    ),
    (
        "geth cdetrio7",
        "17c139df0efee0f766bc0204762b774362e4ded88953a39ce849a8a7fa163fa901e0559bacb160664764a357af8a9fe70baa9258e0b959273ffc5718c6d4cc7c30644e72e131a029b85045b68181585d2833e84879b9709143e1f593f0000000",
        "17c139df0efee0f766bc0204762b774362e4ded88953a39ce849a8a7fa163fa92e83f8d734803fc370eba25ed1f6b8768bd6d83887b87165fc2434fe11a830cb",
    ),
    (
        "geth cdetrio8",
        "17c139df0efee0f766bc0204762b774362e4ded88953a39ce849a8a7fa163fa901e0559bacb160664764a357af8a9fe70baa9258e0b959273ffc5718c6d4cc7c0000000000000000000000000000000100000000000000000000000000000000",
        "221a3577763877920d0d14a91cd59b9479f83b87a653bb41f82a3f6f120cea7c2752c7f64cdd7f0e494bff7b60419f242210f2026ed2ec70f89f78a4c56a1f15",
    ),
    (
        "geth cdetrio9",
        "17c139df0efee0f766bc0204762b774362e4ded88953a39ce849a8a7fa163fa901e0559bacb160664764a357af8a9fe70baa9258e0b959273ffc5718c6d4cc7c0000000000000000000000000000000000000000000000000000000000000009",
        "228e687a379ba154554040f8821f4e41ee2be287c201aa9c3bc02c9dd12f1e691e0fd6ee672d04cfd924ed8fdc7ba5f2d06c53c1edc30f65f2af5a5b97f0a76a",
    ),
    (
        "geth cdetrio10",
        "17c139df0efee0f766bc0204762b774362e4ded88953a39ce849a8a7fa163fa901e0559bacb160664764a357af8a9fe70baa9258e0b959273ffc5718c6d4cc7c0000000000000000000000000000000000000000000000000000000000000001",
        "17c139df0efee0f766bc0204762b774362e4ded88953a39ce849a8a7fa163fa901e0559bacb160664764a357af8a9fe70baa9258e0b959273ffc5718c6d4cc7c",
    ),
    (
        "geth cdetrio11",
        "039730ea8dff1254c0fee9c0ea777d29a9c710b7e616683f194f18c43b43b869073a5ffcc6fc7a28c30723d6e58ce577356982d65b833a5a5c15bf9024b43d98ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff",
        "00a1a234d08efaa2616607e31eca1980128b00b415c845ff25bba3afcb81dc00242077290ed33906aeb8e42fd98c41bcb9057ba03421af3f2d08cfc441186024",
    ),
    (
        "geth cdetrio12",
        "039730ea8dff1254c0fee9c0ea777d29a9c710b7e616683f194f18c43b43b869073a5ffcc6fc7a28c30723d6e58ce577356982d65b833a5a5c15bf9024b43d9830644e72e131a029b85045b68181585d2833e84879b9709143e1f593f0000000",
        "039730ea8dff1254c0fee9c0ea777d29a9c710b7e616683f194f18c43b43b8692929ee761a352600f54921df9bf472e66217e7bb0cee9032e00acc86b3c8bfaf",
    ),
    (
        "geth cdetrio13",
        "039730ea8dff1254c0fee9c0ea777d29a9c710b7e616683f194f18c43b43b869073a5ffcc6fc7a28c30723d6e58ce577356982d65b833a5a5c15bf9024b43d980000000000000000000000000000000100000000000000000000000000000000",
        "1071b63011e8c222c5a771dfa03c2e11aac9666dd097f2c620852c3951a4376a2f46fe2f73e1cf310a168d56baa5575a8319389d7bfa6b29ee2d908305791434",
    ),
    (
        "geth cdetrio14",
        "039730ea8dff1254c0fee9c0ea777d29a9c710b7e616683f194f18c43b43b869073a5ffcc6fc7a28c30723d6e58ce577356982d65b833a5a5c15bf9024b43d980000000000000000000000000000000000000000000000000000000000000009",
        "19f75b9dd68c080a688774a6213f131e3052bd353a304a189d7a2ee367e3c2582612f545fb9fc89fde80fd81c68fc7dcb27fea5fc124eeda69433cf5c46d2d7f",
    ),
    (
        "geth cdetrio15",
        "039730ea8dff1254c0fee9c0ea777d29a9c710b7e616683f194f18c43b43b869073a5ffcc6fc7a28c30723d6e58ce577356982d65b833a5a5c15bf9024b43d980000000000000000000000000000000000000000000000000000000000000001",
        "039730ea8dff1254c0fee9c0ea777d29a9c710b7e616683f194f18c43b43b869073a5ffcc6fc7a28c30723d6e58ce577356982d65b833a5a5c15bf9024b43d98",
    ),
    (
        "geth zeroScalar",
        "039730ea8dff1254c0fee9c0ea777d29a9c710b7e616683f194f18c43b43b869073a5ffcc6fc7a28c30723d6e58ce577356982d65b833a5a5c15bf9024b43d980000000000000000000000000000000000000000000000000000000000000000",
        "00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000",
    ),
    (
        "EELS bn128_mul",
        "1a87b0584ce92f4593d161480614f2989035225609f08058ccfa3d0f940febe31a2f3c951f6dadcc7ee9007dff81504b0fcd6d7cf59996efdc33d92bf7f9f8f6ffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffffff",
        "2cde5879ba6f13c0b5aa4ef627f159a3347df9722efce88a9afbb20b763b4c411aa7e43076f6aee272755a7f9b84832e71559ba0d2e0b17d5f9f01755e5b0d11",
    ),
    (
        "EELS bn128_mul_1_2_2_scalar",
        "000000000000000000000000000000000000000000000000000000000000000100000000000000000000000000000000000000000000000000000000000000020000000000000000000000000000000000000000000000000000000000000002",
        "030644e72e131a029b85045b68181585d97816a916871ca8d3c208c16d87cfd315ed738c0e0a7c92e7845f96b2ae9c0a68a6a449e3538fc7ff3ebf7a5a18a2c4",
    ),
    (
        "EELS bn128_mul_1_2_32_byte_scalar",
        "0000000000000000000000000000000000000000000000000000000000000001000000000000000000000000000000000000000000000000000000000000000225f8c89ea3437f44f8fc8b6bfbb6312074dc6f983809a5e809ff4e1d076dd585",
        "1cac604339003de7adc2830d10633c636163d57f17f330ece0864aed13e620a5053bf3ce58bd4c6df17b173e5bd5643edc3ef0e2b68cced2d1b2a06ee8ce6e1d",
    ),
    (
        "EELS bn128_mul_32_byte_coord_and_2_scalar",
        "089142debb13c461f61523586a60732d8b69c5b38a3380a74da7b2961d867dbf2d5fc7bbc013c16d7945f190b232eacc25da675c0eb093fe6b9f1b4b4e107b360000000000000000000000000000000000000000000000000000000000000002",
        "05140b85cb47c0ee340183419ad8a8b506c10f29090143eed24fc18fa09cdf5602c1260e6a7f64ea036462441b829a5a50e1dd9fdf59e0e6491998d40c197257",
    ),
    (
        "EELS bn128_mul_32_byte_coord_and_scalar",
        "089142debb13c461f61523586a60732d8b69c5b38a3380a74da7b2961d867dbf2d5fc7bbc013c16d7945f190b232eacc25da675c0eb093fe6b9f1b4b4e107b3625f8c89ea3437f44f8fc8b6bfbb6312074dc6f983809a5e809ff4e1d076dd585",
        "2941869105523b2a0f2b7a1a9d57bbb09cd4db8d2c9fa3493958c73ba2a858d12988fe69f24f379d94accb305909c984f836e3431a8e74b6bbdb584dc81beda8",
    ),
];
