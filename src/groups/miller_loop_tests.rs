//! The precomputation of the Miller loop in affine coordinates against the one in projective
//! coordinates, which it replaced, and the pairing vectors of EIP-197.

use super::{
    miller_loop_batch, miller_loop_of_pairs, pairing_batch, AffineG, EllCoeffs, G1Params, G2Params,
    G2Precomp, GroupElement, Slopes, AFFINE_STEPS, G1, G2,
};
use crate::fields::{FieldElement, Fq12, Fq2};
use alloc::vec::Vec;
use rand::{rngs::StdRng, SeedableRng};

fn rng() -> StdRng {
    StdRng::seed_from_u64(171)
}

/// The affine precomputation of `q` with the slopes of `slopes`.
fn affine(q: &AffineG<G2Params>, slopes: &mut Slopes) -> Option<G2Precomp> {
    let q1 = q.mul_by_q();
    let q2 = -(q1.mul_by_q());
    q.precompute_affine(&q1, &q2, slopes)
}

/// The words of an answer that gives `slopes`, as the host encodes them.
fn answer_of(slopes: &[Fq2]) -> Vec<u64> {
    let mut words = Vec::new();
    for lambda in slopes {
        for c in [lambda.real(), lambda.imaginary()] {
            let limbs = crate::arith::U256::from(*c).0;
            for limb in limbs {
                words.push(limb as u64);
                words.push((limb >> 64) as u64);
            }
        }
    }
    words
}

/// The slopes of `q`'s steps: each line's `ell_vv` is minus its slope.
fn slopes_of(q: &AffineG<G2Params>) -> Vec<Fq2> {
    affine(q, &mut Slopes::computed())
        .unwrap()
        .coeffs
        .iter()
        .map(|c| -c.ell_vv)
        .collect()
}

#[test]
fn the_hosts_slopes_give_the_computed_coefficients() {
    let mut rng = rng();
    for _ in 0..5 {
        let q = G2::random(&mut rng).to_affine().unwrap();
        let slopes = slopes_of(&q);
        assert_eq!(slopes.len(), AFFINE_STEPS);
        let answer = answer_of(&slopes);
        let mut given = Slopes::from_host(&answer).unwrap();
        let precomputed = affine(&q, &mut given).unwrap();
        given.finish();
        assert_eq!(precomputed, q.precompute());
    }
}

#[test]
fn an_empty_answer_uses_projective_coefficients() {
    let q = G2::one().to_affine().unwrap();
    let q1 = q.mul_by_q();
    let q2 = -q1.mul_by_q();
    let projective = q.precompute_projective();
    assert_eq!(q.precompute_from_host(&q1, &q2, &[]), projective);
    let answer = answer_of(&slopes_of(&q));
    assert_eq!(q.precompute_from_host(&q1, &q2, &answer), q.precompute());
}

#[test]
fn the_public_miller_loop_uses_projective_coefficients() {
    let p = G1::one();
    let q = G2::one();
    let p_affine = p.to_affine().unwrap();
    let q_affine = q.to_affine().unwrap();
    let projective = q_affine.precompute_projective().miller_loop(&p_affine);

    let raw = crate::miller_loop_batch(&[(crate::G2(q), crate::G1(p))]).unwrap();
    assert_eq!(raw.0, projective);
}

#[test]
fn pairing_an_unchecked_point_outside_the_curve_uses_projective_coefficients() {
    let p = G1::one();
    let q = AffineG::<G2Params>::new_unchecked(Fq2::one(), Fq2::one());
    assert!(matches!(
        AffineG::<G2Params>::new(q.x, q.y),
        Err(super::Error::NotOnCurve)
    ));
    let projective = q
        .precompute_projective()
        .miller_loop(&p.to_affine().unwrap());
    let q = q.to_jacobian();
    assert_eq!(miller_loop_of_pairs(&[p], &[q]), Some(projective));

    let expected = projective.final_exponentiation().unwrap();
    let (p, q) = (crate::G1(p), crate::G2(q));
    assert_eq!(crate::pairing(p, q).0, expected);
    assert_eq!(crate::pairing_batch(&[(p, q)]).0, expected);
    assert_eq!(crate::pairing_check(&[(p, q)]), expected == Fq12::one());
}

#[test]
#[should_panic(expected = "the host gave a wrong slope")]
fn a_wrong_slope_panics() {
    let q = G2::random(&mut rng()).to_affine().unwrap();
    let mut slopes = slopes_of(&q);
    slopes[40] = slopes[40] + Fq2::one();
    let answer = answer_of(&slopes);
    let _ = affine(&q, &mut Slopes::from_host(&answer).unwrap());
}

#[test]
#[should_panic(expected = "a number of slopes other than the steps take")]
fn an_answer_of_another_length_panics() {
    let q = G2::random(&mut rng()).to_affine().unwrap();
    let answer = answer_of(&slopes_of(&q));
    let _ = Slopes::from_host(&answer[..answer.len() - 8]);
}

#[test]
#[should_panic(expected = "a coefficient out of range")]
fn a_slope_out_of_range_panics() {
    let q = G2::random(&mut rng()).to_affine().unwrap();
    let mut answer = answer_of(&slopes_of(&q));
    // The real part of the first slope, all ones: above the modulus.
    answer[0..4].copy_from_slice(&[u64::MAX; 4]);
    let _ = affine(&q, &mut Slopes::from_host(&answer).unwrap());
}

#[test]
fn the_words_of_an_element_are_its_coefficients() {
    let mut rng = rng();
    let x = Fq2::random(&mut rng);
    assert_eq!(Fq2::from_le_words(&answer_of(&[x])), Some(x));
}

/// The request for G2's generator is the one pico's hook for fd 19 is tested with
/// (`G2_SLOPES_GENERATOR_REQUEST` in its `vm/src/emulator/riscv/hook/tests.rs`).
#[test]
fn the_request_for_the_generator_is_the_one_the_hook_is_tested_with() {
    let q = G2::one().to_affine().unwrap();
    let q1 = q.mul_by_q();
    let q2 = -(q1.mul_by_q());
    let expected = from_hex(concat!(
        "1800deef121f1e76426a00665e5c4479674322d4f75edadd46debd5cd992f6ed198e9393920d483a7260bfb731fb5d25",
        "f1aa493335a9e71297e485b7aef312c212c85ea5db8c6deb4aab71808dcb408fe3d1e7690c43d37b4ce6cc0166fa7daa",
        "090689d0585ff075ec9e99ad690c3395bc4b313370b38ef355acdadcd122975b1e90992b13fc8e562f6839592f0f452b",
        "62d162aea782a401520fddb6b3cd62500d6b98e29dca4786eaf4ea76d5e5883ed4169e25e55f247b9f5ac1e62410e140",
        "0957319384dacb13be8dc707070ab3d2f7279a2907b2f1aa942881b2d7c9d081211deca8c1d666d2bbf7862af1db06c4",
        "60561e089558a2fbdfdd52b511756e532f05d40e0a908579339a64b1e404b9ddc3ff696d01800a9069601c4e6c6942b9",
        "148e02f3766351d2edd3ec9bfeac8977e491187c53713c2e1ba2afaed69531bf12c85ea5db8c6deb4aab71808dcb408f",
        "e3d1e7690c43d37b4ce6cc0166fa7daa090689d0585ff075ec9e99ad690c3395bc4b313370b38ef355acdadcd122975b",
    ));
    assert_eq!(Slopes::request_bytes(&q, &q1, &q2), expected);
}

/// The pairing of the pairs, from coefficients precomputed in projective coordinates.
fn pairing_batch_projective(ps: &[G1], qs: &[G2]) -> Fq12 {
    let mut p_affines: Vec<AffineG<G1Params>> = Vec::new();
    let mut q_precomputes: Vec<G2Precomp> = Vec::new();
    for (p, q) in ps.iter().zip(qs.iter()) {
        if let (Some(p), Some(q)) = (p.to_affine(), q.to_affine()) {
            p_affines.push(p);
            q_precomputes.push(q.precompute_projective());
        }
    }
    if q_precomputes.is_empty() {
        return Fq12::one();
    }
    miller_loop_batch(&q_precomputes, &p_affines)
        .final_exponentiation()
        .expect("miller loop cannot produce zero")
}

#[test]
fn each_affine_line_is_the_projective_line_times_an_element_of_fq2() {
    let mut rng = rng();
    for _ in 0..20 {
        let q = G2::random(&mut rng).to_affine().unwrap();
        let affine =
            affine(&q, &mut Slopes::computed()).expect("no step of a point of G2 divides by zero");
        let projective = q.precompute_projective();
        assert_eq!(affine.coeffs.len(), 87);
        assert_eq!(affine.coeffs.len(), projective.coeffs.len());
        assert_eq!(affine, q.precompute());

        for (a, p) in affine.coeffs.iter().zip(projective.coeffs.iter()) {
            // The factor is `p.ell_vw`, since `a.ell_vw` is 1.
            assert_eq!(a.ell_vw, Fq2::one());
            assert!(!p.ell_vw.is_zero());
            assert_eq!(a.ell_0 * p.ell_vw, p.ell_0);
            assert_eq!(a.ell_vv * p.ell_vw, p.ell_vv);
        }
    }
}

#[test]
fn the_pairing_is_the_one_of_the_projective_coefficients() {
    let mut rng = rng();
    for n in [1, 2, 3, 6] {
        let ps: Vec<G1> = (0..n).map(|_| G1::random(&mut rng)).collect();
        let qs: Vec<G2> = (0..n).map(|_| G2::random(&mut rng)).collect();
        assert_eq!(pairing_batch(&ps, &qs), pairing_batch_projective(&ps, &qs));
    }
}

#[test]
fn the_points_of_the_steps_are_the_sum_and_the_double() {
    let mut rng = rng();
    for _ in 0..20 {
        let a = G2::random(&mut rng);
        let b = G2::random(&mut rng);

        let mut doubled = a.to_affine().unwrap();
        doubled
            .doubling_step_affine(&mut Slopes::computed())
            .unwrap();
        assert_eq!(doubled, a.double().to_affine().unwrap());

        let mut sum = a.to_affine().unwrap();
        sum.addition_step_affine(&b.to_affine().unwrap(), &mut Slopes::computed())
            .unwrap();
        assert_eq!(sum, (a + b).to_affine().unwrap());
    }
}

#[test]
fn a_step_that_divides_by_zero_gives_none() {
    let mut rng = rng();
    let q = G2::random(&mut rng).to_affine().unwrap();

    // A tangent at `y = 0`; the step reads no more of the point than its coordinates.
    let mut flat: AffineG<G2Params> = AffineG {
        x: q.x,
        y: Fq2::zero(),
    };
    assert!(flat.doubling_step_affine(&mut Slopes::computed()).is_none());

    // A chord through a point and its opposite, and through a point and itself.
    let mut r = q;
    assert!(r
        .addition_step_affine(&-q, &mut Slopes::computed())
        .is_none());
    assert!(r
        .addition_step_affine(&q, &mut Slopes::computed())
        .is_none());
    assert_eq!(r, q, "a step that gives none leaves the point as it was");
}

#[test]
fn a_coefficient_of_one_gives_the_line_that_scaling_gives() {
    let mut rng = rng();
    let p = G1::random(&mut rng).to_affine().unwrap();
    let c = EllCoeffs {
        ell_0: Fq2::random(&mut rng),
        ell_vw: Fq2::one(),
        ell_vv: Fq2::random(&mut rng),
    };
    let (ell_0, ell_vw, ell_vv) = c.at(&p);
    assert_eq!(ell_0, c.ell_0);
    assert_eq!(ell_vw, c.ell_vw.scale(p.y));
    assert_eq!(ell_vv, c.ell_vv.scale(p.x));
}

/// The bytes of a hexadecimal string.
fn from_hex(hex: &str) -> Vec<u8> {
    assert!(hex.len().is_multiple_of(2));
    (0..hex.len())
        .step_by(2)
        .map(|i| u8::from_str_radix(&hex[i..i + 2], 16).unwrap())
        .collect()
}

/// The pairs of an input of the precompile, 192 bytes each, as EIP-197 encodes them: `x` and `y`
/// of the point of G1, then those of the point of G2 with the imaginary part first. Zero
/// coordinates encode the point at infinity.
fn pairs_of(input: &[u8]) -> (Vec<crate::G1>, Vec<crate::G2>) {
    use crate::{AffineG1, AffineG2, Fq as PubFq, Fq2 as PubFq2, Group, G1 as PubG1, G2 as PubG2};

    assert!(input.len().is_multiple_of(192));
    let fq = |bytes: &[u8]| PubFq::from_slice(bytes).unwrap();
    let mut ps = Vec::new();
    let mut qs = Vec::new();
    for pair in input.chunks(192) {
        let (x, y) = (fq(&pair[0..32]), fq(&pair[32..64]));
        ps.push(if x.is_zero() && y.is_zero() {
            PubG1::zero()
        } else {
            AffineG1::new(x, y).unwrap().into()
        });

        let x = PubFq2::new(fq(&pair[96..128]), fq(&pair[64..96]));
        let y = PubFq2::new(fq(&pair[160..192]), fq(&pair[128..160]));
        qs.push(if x.is_zero() && y.is_zero() {
            PubG2::zero()
        } else {
            AffineG2::new(x, y).unwrap().into()
        });
    }
    (ps, qs)
}

#[test]
fn the_pairing_vectors_of_eip_197() {
    for (name, input, holds) in EIP_197_VECTORS {
        let (ps, qs) = pairs_of(&from_hex(input));
        let pairs: Vec<_> = ps.iter().copied().zip(qs.iter().copied()).collect();
        assert_eq!(
            crate::pairing_batch(&pairs) == crate::Gt::one(),
            *holds,
            "{name}"
        );

        let ps: Vec<G1> = ps.iter().map(|p| p.0).collect();
        let qs: Vec<G2> = qs.iter().map(|q| q.0).collect();
        assert_eq!(
            pairing_batch(&ps, &qs),
            pairing_batch_projective(&ps, &qs),
            "{name}"
        );
    }
}

/// The pairing vectors of EIP-197 that go-ethereum tests its precompile with
/// (`core/vm/testdata/precompiles/bn256Pairing.json`): a name, the input, and whether the
/// pairing check holds.
const EIP_197_VECTORS: &[(&str, &str, bool)] = &[
    (
        "jeff1",
        concat!(
            "1c76476f4def4bb94541d57ebba1193381ffa7aa76ada664dd31c16024c43f593034dd2920f673e204fee281",
            "1c678745fc819b55d3e9d294e45c9b03a76aef41209dd15ebff5d46c4bd888e51a93cf99a7329636c6351439",
            "6b4a452003a35bf704bf11ca01483bfa8b34b43561848d28905960114c8ac04049af4b6315a416782bb8324a",
            "f6cfc93537a2ad1a445cfd0ca2a71acd7ac41fadbf933c2a51be344d120a2a4cf30c1bf9845f20c6fe39e07e",
            "a2cce61f0c9bb048165fe5e4de877550111e129f1cf1097710d41c4ac70fcdfa5ba2023c6ff1cbeac322de49",
            "d1b6df7c2032c61a830e3c17286de9462bf242fca2883585b93870a73853face6a6bf411198e9393920d483a",
            "7260bfb731fb5d25f1aa493335a9e71297e485b7aef312c21800deef121f1e76426a00665e5c4479674322d4",
            "f75edadd46debd5cd992f6ed090689d0585ff075ec9e99ad690c3395bc4b313370b38ef355acdadcd122975b",
            "12c85ea5db8c6deb4aab71808dcb408fe3d1e7690c43d37b4ce6cc0166fa7daa",
        ),
        true,
    ),
    (
        "jeff2",
        concat!(
            "2eca0c7238bf16e83e7a1e6c5d49540685ff51380f309842a98561558019fc0203d3260361bb8451de5ff5ec",
            "d17f010ff22f5c31cdf184e9020b06fa5997db841213d2149b006137fcfb23036606f848d638d576a120ca98",
            "1b5b1a5f9300b3ee2276cf730cf493cd95d64677bbb75fc42db72513a4c1e387b476d056f80aa75f21ee6226",
            "d31426322afcda621464d0611d226783262e21bb3bc86b537e986237096df1f82dff337dd5972e32a8ad43e2",
            "8a78a96a823ef1cd4debe12b6552ea5f06967a1237ebfeca9aaae0d6d0bab8e28c198c5a339ef8a2407e31cd",
            "ac516db922160fa257a5fd5b280642ff47b65eca77e626cb685c84fa6d3b6882a283ddd1198e9393920d483a",
            "7260bfb731fb5d25f1aa493335a9e71297e485b7aef312c21800deef121f1e76426a00665e5c4479674322d4",
            "f75edadd46debd5cd992f6ed090689d0585ff075ec9e99ad690c3395bc4b313370b38ef355acdadcd122975b",
            "12c85ea5db8c6deb4aab71808dcb408fe3d1e7690c43d37b4ce6cc0166fa7daa",
        ),
        true,
    ),
    (
        "jeff3",
        concat!(
            "0f25929bcb43d5a57391564615c9e70a992b10eafa4db109709649cf48c50dd216da2f5cb6be7a0aa72c440c",
            "53c9bbdfec6c36c7d515536431b3a865468acbba2e89718ad33c8bed92e210e81d1853435399a271913a6520",
            "736a4729cf0d51eb01a9e2ffa2e92599b68e44de5bcf354fa2642bd4f26b259daa6f7ce3ed57aeb314a9a87b",
            "789a58af499b314e13c3d65bede56c07ea2d418d6874857b70763713178fb49a2d6cd347dc58973ff49613a2",
            "0757d0fcc22079f9abd10c3baee245901b9e027bd5cfc2cb5db82d4dc9677ac795ec500ecd47deee3b5da006",
            "d6d049b811d7511c78158de484232fc68daf8a45cf217d1c2fae693ff5871e8752d73b21198e9393920d483a",
            "7260bfb731fb5d25f1aa493335a9e71297e485b7aef312c21800deef121f1e76426a00665e5c4479674322d4",
            "f75edadd46debd5cd992f6ed090689d0585ff075ec9e99ad690c3395bc4b313370b38ef355acdadcd122975b",
            "12c85ea5db8c6deb4aab71808dcb408fe3d1e7690c43d37b4ce6cc0166fa7daa",
        ),
        true,
    ),
    (
        "jeff4",
        concat!(
            "2f2ea0b3da1e8ef11914acf8b2e1b32d99df51f5f4f206fc6b947eae860eddb6068134ddb33dc888ef446b64",
            "8d72338684d678d2eb2371c61a50734d78da4b7225f83c8b6ab9de74e7da488ef02645c5a16a6652c3c71a15",
            "dc37fe3a5dcb7cb122acdedd6308e3bb230d226d16a105295f523a8a02bfc5e8bd2da135ac4c245d065bbad9",
            "2e7c4e31bf3757f1fe7362a63fbfee50e7dc68da116e67d600d9bf6806d302580dc0661002994e7cd3a7f224",
            "e7ddc27802777486bf80f40e4ca3cfdb186bac5188a98c45e6016873d107f5cd131f3a3e339d0375e58bd621",
            "9347b008122ae2b09e539e152ec5364e7e2204b03d11d3caa038bfc7cd499f8176aacbee1f39e4e4afc4bc74",
            "790a4a028aff2c3d2538731fb755edefd8cb48d6ea589b5e283f150794b6736f670d6a1033f9b46c6f5204f5",
            "0813eb85c8dc4b59db1c5d39140d97ee4d2b36d99bc49974d18ecca3e7ad51011956051b464d9e27d46cc25e",
            "0764bb98575bd466d32db7b15f582b2d5c452b36aa394b789366e5e3ca5aabd415794ab061441e51d01e9464",
            "0b7e3084a07e02c78cf3103c542bc5b298669f211b88da1679b0b64a63b7e0e7bfe52aae524f73a55be7fe70",
            "c7e9bfc94b4cf0da1213d2149b006137fcfb23036606f848d638d576a120ca981b5b1a5f9300b3ee2276cf73",
            "0cf493cd95d64677bbb75fc42db72513a4c1e387b476d056f80aa75f21ee6226d31426322afcda621464d061",
            "1d226783262e21bb3bc86b537e986237096df1f82dff337dd5972e32a8ad43e28a78a96a823ef1cd4debe12b",
            "6552ea5f",
        ),
        true,
    ),
    (
        "jeff5",
        concat!(
            "20a754d2071d4d53903e3b31a7e98ad6882d58aec240ef981fdf0a9d22c5926a29c853fcea789887315916bb",
            "eb89ca37edb355b4f980c9a12a94f30deeed30211213d2149b006137fcfb23036606f848d638d576a120ca98",
            "1b5b1a5f9300b3ee2276cf730cf493cd95d64677bbb75fc42db72513a4c1e387b476d056f80aa75f21ee6226",
            "d31426322afcda621464d0611d226783262e21bb3bc86b537e986237096df1f82dff337dd5972e32a8ad43e2",
            "8a78a96a823ef1cd4debe12b6552ea5f1abb4a25eb9379ae96c84fff9f0540abcfc0a0d11aeda02d4f37e4ba",
            "f74cb0c11073b3ff2cdbb38755f8691ea59e9606696b3ff278acfc098fa8226470d03869217cee0a9ad79a44",
            "93b5253e2e4e3a39fc2df38419f230d341f60cb064a0ac290a3d76f140db8418ba512272381446eb73958670",
            "f00cf46f1d9e64cba057b53c26f64a8ec70387a13e41430ed3ee4a7db2059cc5fc13c067194bcc0cb49a9855",
            "2fd72bd9edb657346127da132e5b82ab908f5816c826acb499e22f2412d1a2d70f25929bcb43d5a573915646",
            "15c9e70a992b10eafa4db109709649cf48c50dd2198a1f162a73261f112401aa2db79c7dab1533c9935c7729",
            "0a6ce3b191f2318d198e9393920d483a7260bfb731fb5d25f1aa493335a9e71297e485b7aef312c21800deef",
            "121f1e76426a00665e5c4479674322d4f75edadd46debd5cd992f6ed090689d0585ff075ec9e99ad690c3395",
            "bc4b313370b38ef355acdadcd122975b12c85ea5db8c6deb4aab71808dcb408fe3d1e7690c43d37b4ce6cc01",
            "66fa7daa",
        ),
        true,
    ),
    (
        "jeff6",
        concat!(
            "1c76476f4def4bb94541d57ebba1193381ffa7aa76ada664dd31c16024c43f593034dd2920f673e204fee281",
            "1c678745fc819b55d3e9d294e45c9b03a76aef41209dd15ebff5d46c4bd888e51a93cf99a7329636c6351439",
            "6b4a452003a35bf704bf11ca01483bfa8b34b43561848d28905960114c8ac04049af4b6315a416782bb8324a",
            "f6cfc93537a2ad1a445cfd0ca2a71acd7ac41fadbf933c2a51be344d120a2a4cf30c1bf9845f20c6fe39e07e",
            "a2cce61f0c9bb048165fe5e4de877550111e129f1cf1097710d41c4ac70fcdfa5ba2023c6ff1cbeac322de49",
            "d1b6df7c103188585e2364128fe25c70558f1560f4f9350baf3959e603cc91486e110936198e9393920d483a",
            "7260bfb731fb5d25f1aa493335a9e71297e485b7aef312c21800deef121f1e76426a00665e5c4479674322d4",
            "f75edadd46debd5cd992f6ed090689d0585ff075ec9e99ad690c3395bc4b313370b38ef355acdadcd122975b",
            "12c85ea5db8c6deb4aab71808dcb408fe3d1e7690c43d37b4ce6cc0166fa7daa",
        ),
        false,
    ),
    (
        "empty_data",
        "",
        true,
    ),
    (
        "one_point",
        concat!(
            "0000000000000000000000000000000000000000000000000000000000000001000000000000000000000000",
            "0000000000000000000000000000000000000002198e9393920d483a7260bfb731fb5d25f1aa493335a9e712",
            "97e485b7aef312c21800deef121f1e76426a00665e5c4479674322d4f75edadd46debd5cd992f6ed090689d0",
            "585ff075ec9e99ad690c3395bc4b313370b38ef355acdadcd122975b12c85ea5db8c6deb4aab71808dcb408f",
            "e3d1e7690c43d37b4ce6cc0166fa7daa",
        ),
        false,
    ),
    (
        "two_point_match_2",
        concat!(
            "0000000000000000000000000000000000000000000000000000000000000001000000000000000000000000",
            "0000000000000000000000000000000000000002198e9393920d483a7260bfb731fb5d25f1aa493335a9e712",
            "97e485b7aef312c21800deef121f1e76426a00665e5c4479674322d4f75edadd46debd5cd992f6ed090689d0",
            "585ff075ec9e99ad690c3395bc4b313370b38ef355acdadcd122975b12c85ea5db8c6deb4aab71808dcb408f",
            "e3d1e7690c43d37b4ce6cc0166fa7daa00000000000000000000000000000000000000000000000000000000",
            "000000010000000000000000000000000000000000000000000000000000000000000002198e9393920d483a",
            "7260bfb731fb5d25f1aa493335a9e71297e485b7aef312c21800deef121f1e76426a00665e5c4479674322d4",
            "f75edadd46debd5cd992f6ed275dc4a288d1afb3cbb1ac09187524c7db36395df7be3b99e673b13a075a65ec",
            "1d9befcd05a5323e6da4d435f3b617cdb3af83285c2df711ef39c01571827f9d",
        ),
        true,
    ),
    (
        "two_point_match_3",
        concat!(
            "0000000000000000000000000000000000000000000000000000000000000001000000000000000000000000",
            "0000000000000000000000000000000000000002203e205db4f19b37b60121b83a7333706db86431c6d83584",
            "9957ed8c3928ad7927dc7234fd11d3e8c36c59277c3e6f149d5cd3cfa9a62aee49f8130962b4b3b9195e8aa5",
            "b7827463722b8c153931579d3505566b4edf48d498e185f0509de15204bb53b8977e5f92a0bc372742c48309",
            "44a59b4fe6b1c0466e2a6dad122b5d2e030644e72e131a029b85045b68181585d97816a916871ca8d3c208c1",
            "6d87cfd31a76dae6d3272396d0cbe61fced2bc532edac647851e3ac53ce1cc9c7e645a83198e9393920d483a",
            "7260bfb731fb5d25f1aa493335a9e71297e485b7aef312c21800deef121f1e76426a00665e5c4479674322d4",
            "f75edadd46debd5cd992f6ed090689d0585ff075ec9e99ad690c3395bc4b313370b38ef355acdadcd122975b",
            "12c85ea5db8c6deb4aab71808dcb408fe3d1e7690c43d37b4ce6cc0166fa7daa",
        ),
        true,
    ),
    (
        "two_point_match_4",
        concat!(
            "105456a333e6d636854f987ea7bb713dfd0ae8371a72aea313ae0c32c0bf10160cf031d41b41557f3e7e3ba0",
            "c51bebe5da8e6ecd855ec50fc87efcdeac168bcc0476be093a6d2b4bbf907172049874af11e1b6267606e008",
            "04d3ff0037ec57fd3010c68cb50161b7d1d96bb71edfec9880171954e56871abf3d93cc94d745fa114c059d7",
            "4e5b6c4ec14ae5864ebe23a71781d86c29fb8fb6cce94f70d3de7a2101b33461f39d9e887dbb100f170a2345",
            "dde3c07e256d1dfa2b657ba5cd03042700000000000000000000000000000000000000000000000000000000",
            "0000000100000000000000000000000000000000000000000000000000000000000000021a2c3013d2ea92e1",
            "3c800cde68ef56a294b883f6ac35d25f587c09b1b3c635f7290158a80cd3d66530f74dc94c94adb88f5cdb48",
            "1acca997b6e60071f08a115f2f997f3dbd66a7afe07fe7862ce239edba9e05c5afff7f8a1259c9733b2dfbb9",
            "29d1691530ca701b4a106054688728c9972c8512e9789e9567aae23e302ccd75",
        ),
        true,
    ),
    (
        "ten_point_match_1",
        concat!(
            "0000000000000000000000000000000000000000000000000000000000000001000000000000000000000000",
            "0000000000000000000000000000000000000002198e9393920d483a7260bfb731fb5d25f1aa493335a9e712",
            "97e485b7aef312c21800deef121f1e76426a00665e5c4479674322d4f75edadd46debd5cd992f6ed090689d0",
            "585ff075ec9e99ad690c3395bc4b313370b38ef355acdadcd122975b12c85ea5db8c6deb4aab71808dcb408f",
            "e3d1e7690c43d37b4ce6cc0166fa7daa00000000000000000000000000000000000000000000000000000000",
            "000000010000000000000000000000000000000000000000000000000000000000000002198e9393920d483a",
            "7260bfb731fb5d25f1aa493335a9e71297e485b7aef312c21800deef121f1e76426a00665e5c4479674322d4",
            "f75edadd46debd5cd992f6ed275dc4a288d1afb3cbb1ac09187524c7db36395df7be3b99e673b13a075a65ec",
            "1d9befcd05a5323e6da4d435f3b617cdb3af83285c2df711ef39c01571827f9d000000000000000000000000",
            "0000000000000000000000000000000000000001000000000000000000000000000000000000000000000000",
            "0000000000000002198e9393920d483a7260bfb731fb5d25f1aa493335a9e71297e485b7aef312c21800deef",
            "121f1e76426a00665e5c4479674322d4f75edadd46debd5cd992f6ed090689d0585ff075ec9e99ad690c3395",
            "bc4b313370b38ef355acdadcd122975b12c85ea5db8c6deb4aab71808dcb408fe3d1e7690c43d37b4ce6cc01",
            "66fa7daa00000000000000000000000000000000000000000000000000000000000000010000000000000000",
            "000000000000000000000000000000000000000000000002198e9393920d483a7260bfb731fb5d25f1aa4933",
            "35a9e71297e485b7aef312c21800deef121f1e76426a00665e5c4479674322d4f75edadd46debd5cd992f6ed",
            "275dc4a288d1afb3cbb1ac09187524c7db36395df7be3b99e673b13a075a65ec1d9befcd05a5323e6da4d435",
            "f3b617cdb3af83285c2df711ef39c01571827f9d000000000000000000000000000000000000000000000000",
            "00000000000000010000000000000000000000000000000000000000000000000000000000000002198e9393",
            "920d483a7260bfb731fb5d25f1aa493335a9e71297e485b7aef312c21800deef121f1e76426a00665e5c4479",
            "674322d4f75edadd46debd5cd992f6ed090689d0585ff075ec9e99ad690c3395bc4b313370b38ef355acdadc",
            "d122975b12c85ea5db8c6deb4aab71808dcb408fe3d1e7690c43d37b4ce6cc0166fa7daa0000000000000000",
            "0000000000000000000000000000000000000000000000010000000000000000000000000000000000000000",
            "000000000000000000000002198e9393920d483a7260bfb731fb5d25f1aa493335a9e71297e485b7aef312c2",
            "1800deef121f1e76426a00665e5c4479674322d4f75edadd46debd5cd992f6ed275dc4a288d1afb3cbb1ac09",
            "187524c7db36395df7be3b99e673b13a075a65ec1d9befcd05a5323e6da4d435f3b617cdb3af83285c2df711",
            "ef39c01571827f9d000000000000000000000000000000000000000000000000000000000000000100000000",
            "00000000000000000000000000000000000000000000000000000002198e9393920d483a7260bfb731fb5d25",
            "f1aa493335a9e71297e485b7aef312c21800deef121f1e76426a00665e5c4479674322d4f75edadd46debd5c",
            "d992f6ed090689d0585ff075ec9e99ad690c3395bc4b313370b38ef355acdadcd122975b12c85ea5db8c6deb",
            "4aab71808dcb408fe3d1e7690c43d37b4ce6cc0166fa7daa0000000000000000000000000000000000000000",
            "0000000000000000000000010000000000000000000000000000000000000000000000000000000000000002",
            "198e9393920d483a7260bfb731fb5d25f1aa493335a9e71297e485b7aef312c21800deef121f1e76426a0066",
            "5e5c4479674322d4f75edadd46debd5cd992f6ed275dc4a288d1afb3cbb1ac09187524c7db36395df7be3b99",
            "e673b13a075a65ec1d9befcd05a5323e6da4d435f3b617cdb3af83285c2df711ef39c01571827f9d00000000",
            "0000000000000000000000000000000000000000000000000000000100000000000000000000000000000000",
            "00000000000000000000000000000002198e9393920d483a7260bfb731fb5d25f1aa493335a9e71297e485b7",
            "aef312c21800deef121f1e76426a00665e5c4479674322d4f75edadd46debd5cd992f6ed090689d0585ff075",
            "ec9e99ad690c3395bc4b313370b38ef355acdadcd122975b12c85ea5db8c6deb4aab71808dcb408fe3d1e769",
            "0c43d37b4ce6cc0166fa7daa0000000000000000000000000000000000000000000000000000000000000001",
            "0000000000000000000000000000000000000000000000000000000000000002198e9393920d483a7260bfb7",
            "31fb5d25f1aa493335a9e71297e485b7aef312c21800deef121f1e76426a00665e5c4479674322d4f75edadd",
            "46debd5cd992f6ed275dc4a288d1afb3cbb1ac09187524c7db36395df7be3b99e673b13a075a65ec1d9befcd",
            "05a5323e6da4d435f3b617cdb3af83285c2df711ef39c01571827f9d",
        ),
        true,
    ),
    (
        "ten_point_match_2",
        concat!(
            "0000000000000000000000000000000000000000000000000000000000000001000000000000000000000000",
            "0000000000000000000000000000000000000002203e205db4f19b37b60121b83a7333706db86431c6d83584",
            "9957ed8c3928ad7927dc7234fd11d3e8c36c59277c3e6f149d5cd3cfa9a62aee49f8130962b4b3b9195e8aa5",
            "b7827463722b8c153931579d3505566b4edf48d498e185f0509de15204bb53b8977e5f92a0bc372742c48309",
            "44a59b4fe6b1c0466e2a6dad122b5d2e030644e72e131a029b85045b68181585d97816a916871ca8d3c208c1",
            "6d87cfd31a76dae6d3272396d0cbe61fced2bc532edac647851e3ac53ce1cc9c7e645a83198e9393920d483a",
            "7260bfb731fb5d25f1aa493335a9e71297e485b7aef312c21800deef121f1e76426a00665e5c4479674322d4",
            "f75edadd46debd5cd992f6ed090689d0585ff075ec9e99ad690c3395bc4b313370b38ef355acdadcd122975b",
            "12c85ea5db8c6deb4aab71808dcb408fe3d1e7690c43d37b4ce6cc0166fa7daa000000000000000000000000",
            "0000000000000000000000000000000000000001000000000000000000000000000000000000000000000000",
            "0000000000000002203e205db4f19b37b60121b83a7333706db86431c6d835849957ed8c3928ad7927dc7234",
            "fd11d3e8c36c59277c3e6f149d5cd3cfa9a62aee49f8130962b4b3b9195e8aa5b7827463722b8c153931579d",
            "3505566b4edf48d498e185f0509de15204bb53b8977e5f92a0bc372742c4830944a59b4fe6b1c0466e2a6dad",
            "122b5d2e030644e72e131a029b85045b68181585d97816a916871ca8d3c208c16d87cfd31a76dae6d3272396",
            "d0cbe61fced2bc532edac647851e3ac53ce1cc9c7e645a83198e9393920d483a7260bfb731fb5d25f1aa4933",
            "35a9e71297e485b7aef312c21800deef121f1e76426a00665e5c4479674322d4f75edadd46debd5cd992f6ed",
            "090689d0585ff075ec9e99ad690c3395bc4b313370b38ef355acdadcd122975b12c85ea5db8c6deb4aab7180",
            "8dcb408fe3d1e7690c43d37b4ce6cc0166fa7daa000000000000000000000000000000000000000000000000",
            "00000000000000010000000000000000000000000000000000000000000000000000000000000002203e205d",
            "b4f19b37b60121b83a7333706db86431c6d835849957ed8c3928ad7927dc7234fd11d3e8c36c59277c3e6f14",
            "9d5cd3cfa9a62aee49f8130962b4b3b9195e8aa5b7827463722b8c153931579d3505566b4edf48d498e185f0",
            "509de15204bb53b8977e5f92a0bc372742c4830944a59b4fe6b1c0466e2a6dad122b5d2e030644e72e131a02",
            "9b85045b68181585d97816a916871ca8d3c208c16d87cfd31a76dae6d3272396d0cbe61fced2bc532edac647",
            "851e3ac53ce1cc9c7e645a83198e9393920d483a7260bfb731fb5d25f1aa493335a9e71297e485b7aef312c2",
            "1800deef121f1e76426a00665e5c4479674322d4f75edadd46debd5cd992f6ed090689d0585ff075ec9e99ad",
            "690c3395bc4b313370b38ef355acdadcd122975b12c85ea5db8c6deb4aab71808dcb408fe3d1e7690c43d37b",
            "4ce6cc0166fa7daa000000000000000000000000000000000000000000000000000000000000000100000000",
            "00000000000000000000000000000000000000000000000000000002203e205db4f19b37b60121b83a733370",
            "6db86431c6d835849957ed8c3928ad7927dc7234fd11d3e8c36c59277c3e6f149d5cd3cfa9a62aee49f81309",
            "62b4b3b9195e8aa5b7827463722b8c153931579d3505566b4edf48d498e185f0509de15204bb53b8977e5f92",
            "a0bc372742c4830944a59b4fe6b1c0466e2a6dad122b5d2e030644e72e131a029b85045b68181585d97816a9",
            "16871ca8d3c208c16d87cfd31a76dae6d3272396d0cbe61fced2bc532edac647851e3ac53ce1cc9c7e645a83",
            "198e9393920d483a7260bfb731fb5d25f1aa493335a9e71297e485b7aef312c21800deef121f1e76426a0066",
            "5e5c4479674322d4f75edadd46debd5cd992f6ed090689d0585ff075ec9e99ad690c3395bc4b313370b38ef3",
            "55acdadcd122975b12c85ea5db8c6deb4aab71808dcb408fe3d1e7690c43d37b4ce6cc0166fa7daa00000000",
            "0000000000000000000000000000000000000000000000000000000100000000000000000000000000000000",
            "00000000000000000000000000000002203e205db4f19b37b60121b83a7333706db86431c6d835849957ed8c",
            "3928ad7927dc7234fd11d3e8c36c59277c3e6f149d5cd3cfa9a62aee49f8130962b4b3b9195e8aa5b7827463",
            "722b8c153931579d3505566b4edf48d498e185f0509de15204bb53b8977e5f92a0bc372742c4830944a59b4f",
            "e6b1c0466e2a6dad122b5d2e030644e72e131a029b85045b68181585d97816a916871ca8d3c208c16d87cfd3",
            "1a76dae6d3272396d0cbe61fced2bc532edac647851e3ac53ce1cc9c7e645a83198e9393920d483a7260bfb7",
            "31fb5d25f1aa493335a9e71297e485b7aef312c21800deef121f1e76426a00665e5c4479674322d4f75edadd",
            "46debd5cd992f6ed090689d0585ff075ec9e99ad690c3395bc4b313370b38ef355acdadcd122975b12c85ea5",
            "db8c6deb4aab71808dcb408fe3d1e7690c43d37b4ce6cc0166fa7daa",
        ),
        true,
    ),
    (
        "ten_point_match_3",
        concat!(
            "105456a333e6d636854f987ea7bb713dfd0ae8371a72aea313ae0c32c0bf10160cf031d41b41557f3e7e3ba0",
            "c51bebe5da8e6ecd855ec50fc87efcdeac168bcc0476be093a6d2b4bbf907172049874af11e1b6267606e008",
            "04d3ff0037ec57fd3010c68cb50161b7d1d96bb71edfec9880171954e56871abf3d93cc94d745fa114c059d7",
            "4e5b6c4ec14ae5864ebe23a71781d86c29fb8fb6cce94f70d3de7a2101b33461f39d9e887dbb100f170a2345",
            "dde3c07e256d1dfa2b657ba5cd03042700000000000000000000000000000000000000000000000000000000",
            "0000000100000000000000000000000000000000000000000000000000000000000000021a2c3013d2ea92e1",
            "3c800cde68ef56a294b883f6ac35d25f587c09b1b3c635f7290158a80cd3d66530f74dc94c94adb88f5cdb48",
            "1acca997b6e60071f08a115f2f997f3dbd66a7afe07fe7862ce239edba9e05c5afff7f8a1259c9733b2dfbb9",
            "29d1691530ca701b4a106054688728c9972c8512e9789e9567aae23e302ccd75",
        ),
        true,
    ),
];
