//! The witness that stands in for the final exponentiation, against the final exponentiation
//! itself, and the integers its doc comment relies on: see `Fq12::has_residue_witness`.

use super::fq12::root_of_unity_27;
use super::{FieldElement, Fq12};
use crate::{miller_loop_batch, pairing_batch, pairing_check, Fr, Group, Gt, G1, G2};
use alloc::vec::Vec;
use num_bigint::BigUint;
use rand::{rngs::StdRng, SeedableRng};

fn x() -> BigUint {
    BigUint::from(4965661367192848881u64)
}

/// The modulus of the base field.
fn q() -> BigUint {
    let x = x();
    36u8 * x.pow(4) + 36u8 * x.pow(3) + 24u8 * x.pow(2) + 6u8 * &x + 1u8
}

/// The order of the groups.
fn r() -> BigUint {
    let x = x();
    36u8 * x.pow(4) + 36u8 * x.pow(3) + 18u8 * x.pow(2) + 6u8 * &x + 1u8
}

/// The exponent of the final exponentiation.
fn h() -> BigUint {
    (q().pow(12) - 1u8) / r()
}

/// `6x + 2 + q - q^2 + q^3`, the multiple of `r` the Miller loop walks.
fn lambda() -> BigUint {
    let q = q();
    6u8 * x() + 2u8 + &q + q.pow(3) - q.pow(2)
}

fn pow(a: &Fq12, e: &BigUint) -> Fq12 {
    let mut res = Fq12::one();
    for i in (0..e.bits()).rev() {
        res = res.squared();
        if e.bit(i) {
            res = res * *a;
        }
    }
    res
}

fn inverse_mod(a: &BigUint, m: &BigUint) -> BigUint {
    a.modinv(m).unwrap()
}

/// The 27 powers of the root of unity.
fn roots() -> Vec<Fq12> {
    let w = root_of_unity_27(1);
    let mut roots = alloc::vec![Fq12::one()];
    for _ in 1..27 {
        roots.push(*roots.last().unwrap() * w);
    }
    roots
}

/// A `c` and an `i` with `f * w^i = c^lambda`, for an `f` whose final exponentiation is 1: what
/// a host computes. Those `f` are a cyclic group of order `h = 27 * l`, the product of its parts
/// of order 27 and of order `l`. In the second `lambda` has an inverse; in the first, the 27
/// powers of `w`, the equation is solved by looking.
pub(crate) fn witness(f: &Fq12) -> (Fq12, u8) {
    let (h, lambda) = (h(), lambda());
    let twenty_seven = BigUint::from(27u8);
    let l = &h / &twenty_seven;
    let roots = roots();

    let part_27 = pow(f, &(&l * inverse_mod(&l, &twenty_seven) % &h));
    let j = roots.iter().position(|root| *root == part_27).unwrap();
    let lambda_27 = (&lambda % &twenty_seven)
        .to_u32_digits()
        .first()
        .copied()
        .unwrap_or(0) as usize;
    let (i, t) = (0..3)
        .find_map(|i| {
            (0..27)
                .find(|t| (lambda_27 * t) % 27 == (j + i) % 27)
                .map(|t| (i, t))
        })
        .unwrap();

    let part_l = &twenty_seven * inverse_mod(&twenty_seven, &l) % &h;
    let c_l = pow(f, &(part_l * inverse_mod(&lambda, &l) % &h));
    (roots[t] * c_l, i as u8)
}

fn rng() -> StdRng {
    StdRng::seed_from_u64(169)
}

/// An element whose final exponentiation is 1: an `r`-th power.
fn residue(rng: &mut StdRng) -> Fq12 {
    pow(&Fq12::random(rng), &r())
}

fn final_exponentiation_is_one(f: &Fq12) -> bool {
    f.final_exponentiation() == Some(Fq12::one())
}

/// What the doc comment takes as given, and what a host needs to find a witness.
#[test]
fn the_integers_of_the_witness() {
    let (q, r, h, lambda) = (q(), r(), h(), lambda());
    let zero = BigUint::from(0u8);
    assert_eq!((q.pow(12) - 1u8) % &r, zero);

    // The check: lambda is a multiple of r, and 27 divides h.
    assert_eq!(&lambda % &r, zero);
    assert_eq!(&h % 27u8, zero);

    // The witness: h = 27 * l with 3 not in l, and lambda = 3 * r * m with r * m prime to h.
    assert_ne!(&h % 81u8, zero);
    let m = &lambda / &r;
    assert_eq!(&m % 3u8, zero);
    let gcd = |mut a: BigUint, mut b: BigUint| {
        while b != zero {
            (a, b) = (b.clone(), a % b);
        }
        a
    };
    assert_eq!(gcd(&r * (m / 3u8), h), BigUint::from(1u8));
}

#[test]
fn the_root_of_unity_has_order_27() {
    let roots = roots();
    assert_eq!(roots[26] * roots[1], Fq12::one());
    assert_ne!(roots[9], Fq12::one());
    assert_ne!(roots[3], Fq12::one());
    assert_eq!(root_of_unity_27(0), Fq12::one());
    assert_eq!(root_of_unity_27(2), roots[2]);
    // So the final exponentiation takes it to 1.
    assert!(final_exponentiation_is_one(&roots[1]));
}

#[test]
fn the_power_is_the_power_of_six_x_plus_two() {
    let rng = &mut rng();
    let e = 6u8 * x() + 2u8;
    for _ in 0..3 {
        let a = Fq12::random(rng);
        assert_eq!(a.pow_six_x_plus_two(), pow(&a, &e));
    }
    assert_eq!(Fq12::one().pow_six_x_plus_two(), Fq12::one());
}

#[test]
fn an_element_whose_final_exponentiation_is_one_has_a_witness() {
    let rng = &mut rng();
    let mut seen = [false; 3];
    for _ in 0..12 {
        let f = residue(rng);
        assert!(final_exponentiation_is_one(&f));
        let (c, i) = witness(&f);
        seen[usize::from(i)] = true;
        assert!(f.has_residue_witness(&c, i));
        // It is the witness for that `i` alone, and for that `c` up to a cube root of 1 in the
        // roots of unity: `w^9` to the power lambda is 1.
        assert!(!f.has_residue_witness(&c, (i + 1) % 3));
        assert!(!f.has_residue_witness(&c, (i + 2) % 3));
        assert!(f.has_residue_witness(&(c * roots()[9]), i));
        assert!(!f.has_residue_witness(&(c * roots()[1]), i));
        assert!(!f.has_residue_witness(&(c + Fq12::one()), i));
        assert!(!f.has_residue_witness(&c, 3));
        assert!(!f.has_residue_witness(&Fq12::zero(), i));
    }
    assert_eq!(seen, [true; 3]);
    assert!(Fq12::one().has_residue_witness(&Fq12::one(), 0));
}

/// Whatever `c` the host's formulas give for an element whose final exponentiation is not 1,
/// the check refuses it with every `i`.
#[test]
fn an_element_whose_final_exponentiation_is_not_one_has_none() {
    let rng = &mut rng();
    let (h, lambda) = (h(), lambda());
    let l = &h / 27u8;
    for _ in 0..6 {
        let f = Fq12::random(rng);
        assert!(!final_exponentiation_is_one(&f));
        let c = pow(&f, &(inverse_mod(&lambda, &l) % &h));
        for i in 0..3 {
            assert!(!f.has_residue_witness(&c, i));
            assert!(!f.has_residue_witness(&f, i));
            assert!(!f.has_residue_witness(&Fq12::one(), i));
        }
    }
    // Zero on both sides is no witness.
    assert!(!Fq12::zero().has_residue_witness(&Fq12::zero(), 0));
}

/// On what the Miller loop gives: a product of pairings that is 1, and one that is not.
#[test]
fn the_miller_loop_of_pairings_that_cancel_has_a_witness() {
    let five = Fr::from_str("5").unwrap();
    let seven = Fr::from_str("7").unwrap();
    // e(5P, 7Q) * e(-7P, 5Q) = 1
    let cancel = [
        (G2::one() * seven, G1::one() * five),
        (G2::one() * five, -(G1::one() * seven)),
    ];
    let f = miller_loop_batch(&cancel).unwrap().0;
    assert!(final_exponentiation_is_one(&f));
    let (c, i) = witness(&f);
    assert!(f.has_residue_witness(&c, i));

    // e(5P, 7Q) * e(7P, 5Q) = e(P, Q)^70
    let double = [
        (G2::one() * seven, G1::one() * five),
        (G2::one() * five, G1::one() * seven),
    ];
    let f = miller_loop_batch(&double).unwrap().0;
    assert!(!final_exponentiation_is_one(&f));
    for i in 0..3 {
        assert!(!f.has_residue_witness(&c, i));
    }
}

#[test]
fn an_element_travels_as_its_twelve_coefficients() {
    let rng = &mut rng();
    for _ in 0..5 {
        let a = Fq12::random(rng);
        assert_eq!(Fq12::from_bytes(&a.to_bytes()), Some(a));
    }
    // 1 is the first coefficient, least significant byte last.
    let mut one = [0; 384];
    one[31] = 1;
    assert_eq!(Fq12::one().to_bytes(), one);
    // A coefficient at the modulus, or above it, is no element.
    let mut q_bytes = [0; 32];
    q_bytes[32 - q().to_bytes_be().len()..].copy_from_slice(&q().to_bytes_be());
    for position in [0, 5, 11] {
        let mut bytes = Fq12::one().to_bytes();
        bytes[32 * position..32 * (position + 1)].copy_from_slice(&q_bytes);
        assert_eq!(Fq12::from_bytes(&bytes), None);
        bytes[32 * position..32 * (position + 1)].fill(0xff);
        assert_eq!(Fq12::from_bytes(&bytes), None);
    }
}

#[test]
fn the_hosts_answer_is_a_witness_or_none_or_malformed() {
    let c = Fq12::random(&mut rng());
    let answer = |status: u8, i: u8, c: &[u8]| [&[status, i][..], c].concat();
    assert_eq!(Fq12::residue_witness_in(&[0]), Ok(None));
    for i in 0..3 {
        assert_eq!(
            Fq12::residue_witness_in(&answer(1, i, &c.to_bytes())),
            Ok(Some((c, i)))
        );
    }
    // No bytes, another status, an `i` above 2, a `c` of another length or with a coefficient
    // at the modulus, and bytes after "none".
    assert_eq!(Fq12::residue_witness_in(&[]), Err(()));
    assert_eq!(Fq12::residue_witness_in(&[1]), Err(()));
    assert_eq!(Fq12::residue_witness_in(&[2]), Err(()));
    assert_eq!(Fq12::residue_witness_in(&[0, 0]), Err(()));
    assert_eq!(
        Fq12::residue_witness_in(&answer(2, 0, &c.to_bytes())),
        Err(())
    );
    assert_eq!(
        Fq12::residue_witness_in(&answer(1, 3, &c.to_bytes())),
        Err(())
    );
    assert_eq!(
        Fq12::residue_witness_in(&answer(1, 0, &c.to_bytes()[1..])),
        Err(())
    );
    assert_eq!(Fq12::residue_witness_in(&answer(1, 0, &[0; 385])), Err(()));
    assert_eq!(
        Fq12::residue_witness_in(&answer(1, 0, &[0xff; 384])),
        Err(())
    );
}

/// `pairing_check` is `pairing_batch` compared with 1, whatever the pairs.
#[test]
fn the_check_is_the_batch_compared_with_one() {
    let five = Fr::from_str("5").unwrap();
    let seven = Fr::from_str("7").unwrap();
    let (p, q) = (G1::one(), G2::one());
    let cases: [Vec<(G1, G2)>; 8] = [
        alloc::vec![],
        alloc::vec![(p * five, q * seven), (-(p * seven), q * five)],
        alloc::vec![(p * five, q * seven), (p * seven, q * five)],
        alloc::vec![(p, q)],
        alloc::vec![(p, q), (-p, q)],
        // The point at infinity on either side leaves the pair out.
        alloc::vec![(G1::zero(), q)],
        alloc::vec![(p, G2::zero()), (G1::zero(), G2::zero())],
        alloc::vec![(p, q), (G1::zero(), q), (-p, q)],
    ];
    let expected = [true, true, false, false, true, true, true, true];
    for (pairs, expected) in cases.iter().zip(expected) {
        assert_eq!(pairing_batch(pairs) == Gt::one(), expected);
        assert_eq!(pairing_check(pairs), expected);
    }
}
