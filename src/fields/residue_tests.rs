//! The witness that stands in for the final exponentiation, against the final exponentiation
//! itself, and the integers its doc comment relies on: see `Fq12::has_residue_witness`.

use super::fq12::root_of_unity_27;
use super::{FieldElement, Fq12, Fq6};
use crate::groups::miller_loop_of_pairs;
use crate::{pairing_batch, pairing_check, Fr, Group, Gt, G1, G2};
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

/// `(q^12 - 1) / r`. [`Fq12::final_exponentiation`] raises to a power of it with the same answer:
/// see `the_final_exponentiation_raises_to_k_times_h`.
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

fn pairing_miller_loop(pairs: &[(G1, G2)]) -> Fq12 {
    let (ps, qs): (Vec<_>, Vec<_>) = pairs.iter().map(|&(p, q)| (p.0, q.0)).unzip();
    miller_loop_of_pairs(&ps, &qs).expect("at least one pair of nonzero points")
}

/// On what the Miller loop gives: a product of pairings that is 1, and one that is not.
#[test]
fn the_miller_loop_of_pairings_that_cancel_has_a_witness() {
    let five = Fr::from_str("5").unwrap();
    let seven = Fr::from_str("7").unwrap();
    // e(5P, 7Q) * e(-7P, 5Q) = 1
    let cancel = [
        (G1::one() * five, G2::one() * seven),
        (-(G1::one() * seven), G2::one() * five),
    ];
    let f = pairing_miller_loop(&cancel);
    assert!(final_exponentiation_is_one(&f));
    let (c, i) = witness(&f);
    assert!(f.has_residue_witness(&c, i));

    // e(5P, 7Q) * e(7P, 5Q) = e(P, Q)^70
    let double = [
        (G1::one() * five, G2::one() * seven),
        (G1::one() * seven, G2::one() * five),
    ];
    let f = pairing_miller_loop(&double);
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
fn gcd(mut a: BigUint, mut b: BigUint) -> BigUint {
    let zero = BigUint::from(0u8);
    while b != zero {
        (a, b) = (b.clone(), a % b);
    }
    a
}

/// [`Fq12::final_exponentiation`] raises to `k * h` with `k = 2x(6x^2 + 3x + 1)`, which is prime
/// to `r`. `f^h` is 1 or of order `r`, so `f^(k * h)` is 1 exactly when `f^h` is: the question
/// the witness answers.
#[test]
fn the_final_exponentiation_raises_to_k_times_h() {
    let x = x();
    let k = 2u8 * &x * (6u8 * x.pow(2) + 3u8 * &x + 1u8);
    assert_eq!(gcd(k.clone(), r()), BigUint::from(1u8));
    let rng = &mut rng();
    for _ in 0..2 {
        let f = Fq12::random(rng);
        assert_eq!(f.final_exponentiation(), Some(pow(&f, &(&k * h()))));
    }
}

/// `w` is the tower's generator, the element with `c1 = 1`, to the power `(q^12 - 1) / 27`: the
/// root the host computes, in pico's `hook_bn254_final_exp`. So an `i` means the same on both
/// sides of the hook.
#[test]
fn the_root_of_unity_is_the_one_the_host_computes() {
    let generator = Fq12::new(Fq6::zero(), Fq6::one());
    assert_eq!(
        pow(&generator, &((q().pow(12) - 1u8) / 27u8)),
        root_of_unity_27(1)
    );
}

/// An element whose final exponentiation is 1, `g^r` for a `g` with a few small coefficients,
/// and the host's answer for it: the byte 1, `i`, and `c` as twelve coefficients.
struct KnownAnswer {
    /// The coefficients of `g` that are not 0, as positions in the layout of
    /// [`Fq12::to_bytes`] and their values.
    g: &'static [(usize, u64)],
    i: u8,
    c: [&'static str; 12],
}

impl KnownAnswer {
    fn f(&self) -> Fq12 {
        let mut bytes = [0; 384];
        for &(position, value) in self.g {
            bytes[32 * position + 24..32 * (position + 1)].copy_from_slice(&value.to_be_bytes());
        }
        pow(&Fq12::from_bytes(&bytes).unwrap(), &r())
    }

    fn answer(&self) -> Vec<u8> {
        let mut answer = alloc::vec![1, self.i];
        for coefficient in self.c {
            answer.extend(
                (0..32).map(|k| u8::from_str_radix(&coefficient[2 * k..2 * k + 2], 16).unwrap()),
            );
        }
        answer
    }
}

/// What the host answers for three elements, one for each `i`. pico's hook tests hold the same
/// three and require the host to give exactly these bytes; here they have to pass the check. A
/// change on either side to `w`, to the layout, or to which `c` the host picks fails one of the
/// two. Computed in plain integers, apart from both sides.
const KNOWN_ANSWERS: [KnownAnswer; 3] = [
    KnownAnswer {
        g: &[(0, 1), (6, 1)],
        i: 0,
        c: [
            "2b54539a147ee962f043af46cd97fbeb4f6a097e501e79c3101c6f22c53f7928",
            "00b952d8618256d5f2de0f7e5550ad78a9a0bae3499a5b0afd57a55a96df62d2",
            "07915597dc0f05077f7b986123f4b9742fb1f16178f7fef5233111b323fcee0a",
            "0a4d093ec7dffa3b6834a70cd1e930308cfee7bdda9339bd638190b6a00cc2a7",
            "1febb932cec3b4929494a0d9df8f70211c4cafc858a09ab77be3f590adabe689",
            "07ef2e7c016b3ee0778bdf8efe1eb763a43d7d2637425b88247c1b4ff424609c",
            "0056b97bf35065a05495377433d20f6c4ac0f3558b3d6f903cde846cea1aa62c",
            "07cdf7ee8cbd9b38b80650b4db1fbcbf0f7c030d6553af22b5fe8a20aefbf5d0",
            "013fd9d20130bcf2a4bf2b63a04127ef5ec683341b10eb5ea029c047204f2135",
            "29b9cddcb800808f7b2cfa8592b9a4567d81d8fefb6bdfecad9f851ba4d54a94",
            "2291f1e5c167f9c79779a78c29e5ad7227d9146d045019e70077d1b8ad8cea41",
            "27b621067ea3979af2b9fee28edf4010821a2cfc0f73f4373a2da5ded92ed239",
        ],
    },
    KnownAnswer {
        g: &[(0, 6), (6, 1), (8, 2)],
        i: 1,
        c: [
            "22736e63e3467ad29a5fd46b5ca02ea7d41ae6f819bb42e7b59c2fca9da5afaf",
            "0cceb5c53558958df89136bbc8b77697027a2557886033518c80b165b4817f57",
            "0e0cbb2409c4f293393cd1a6d6cd5187da03242451d305471927603e6e178c23",
            "13415b3f0161709d33a4eb1e498517e7d6b9c9e0c543df675850cbd456b80b06",
            "282a7afa5dccd41dc0fa617a427222e935c79d510ab1a3a2d2852fa69eb9bc95",
            "06d6db992338eab8f5d614ed9e4904492a63d2502895120c9c05f1b805785b6d",
            "12da688bdd4595d89043c189572d8fda3984eac23d2f231a30ea37c8cb3beca9",
            "0afa7b2f2eb10331025d8814eb520ab2296bfd462176e359cc56a34932418301",
            "0c6432533e926503a860362e444d92f2ae8a98956fb25964fc96e6cbdc9df992",
            "26d87756ce7fa9bbcbae2287bdd8e7bcd88c2f00faf6542713fe83a211af9dab",
            "1f84e3b89737f5c859a12de98616c460f459e552504d6fee181671e88380d4e0",
            "002a4f32167d6207742a1806a173fbd30c9dc996ab4663177181b1630813ff22",
        ],
    },
    KnownAnswer {
        g: &[(0, 3), (1, 1), (6, 5)],
        i: 2,
        c: [
            "174c5d8b3672740153b60706f7846fd211349dc562e6132dc0463f51d299d472",
            "11a358b0f7628134fa874ead4fa717c123127dbd967c01ef83350edb90a1e081",
            "014354bfa56951021e7d9a945bd374a47a3b13c7560d7bfe5e2858ae8629c313",
            "133b3647195af7fcc570129a599e0f76d534cb753a170b97c2c5fddf89a94713",
            "0e94f84d457049c902ef656bbac941a497358fcd14a75b1b4f325fd173af4273",
            "124d6ac69843225d8e6644cda517a2aa86efa9735e60489cd09b4174ee49dba1",
            "11ff43a38ca9635a3a39a1a91f49f740de39e6f1d8232b732970e08c4e1996cb",
            "102edc84068e3a95eaceb3c9342a5b183b225abce6890a6744e2f96c80165fa4",
            "1b2f938e3d4db9aecb0119ccf059e716cd5d8efe113ce3ed8360be363960e47a",
            "014c12cb2dd7324a8ecf3bc2f8e86b364a5141a4b684862a17592a0fba735e43",
            "1cffeab4173c5b9b91766f4a5f3b481a4d489ca115f8b8710a0205131d54a61f",
            "2ac350a042440451ff31581238699090cd57349da6c33bd0e7bc20211b1d1381",
        ],
    },
];

#[test]
fn the_hosts_known_answers_pass_the_check() {
    for known in &KNOWN_ANSWERS {
        let f = known.f();
        let answer = known.answer();
        assert_eq!(answer.len(), 386);
        let (c, i) = Fq12::residue_witness_in(&answer).unwrap().unwrap();
        assert_eq!(i, known.i);
        assert!(f.has_residue_witness(&c, i));
        assert!(f.final_exponentiation_is_one_given(&answer));
    }
}

/// The check compares all twelve coefficients: with `f` moved so that the left side of the
/// equation changes in one coefficient and nowhere else, a witness that held is refused, for
/// each of the twelve.
#[test]
fn the_check_compares_every_coefficient() {
    let rng = &mut rng();
    let f = residue(rng);
    let (c, i) = witness(&f);
    assert!(f.has_residue_witness(&c, i));
    // The left side is f * w^i * c^(q^2): adding e / (w^i * c^(q^2)) to f adds e to it.
    let scale = (root_of_unity_27(i) * c.frobenius_map(2))
        .inverse()
        .unwrap();
    for position in 0..12 {
        let mut bytes = [0; 384];
        bytes[32 * position + 31] = 1;
        let e = Fq12::from_bytes(&bytes).unwrap();
        assert!(
            !(f + e * scale).has_residue_witness(&c, i),
            "coefficient {}",
            position
        );
    }
}

/// The products that are 1 in pico's patch-testing guest for this crate
/// (`vm/examples/patch-testing/patches/substate-bn`): e(aP, bQ) e(-abP, Q) for (a, b) = (2, 3),
/// (2, 5) and (2, 2), whose witnesses take i = 0, 1 and 2, so that the guest meets the host's
/// root of unity in each; and the guest's other two, e(5P, 7Q) e(-7P, 5Q) and e(P, Q) e(-P, Q),
/// which take 2. A change to the Miller loop can move them: then pick other (a, b) there.
#[test]
fn the_patch_testing_guests_products_take_every_i() {
    let (p, q) = (G1::one(), G2::one());
    let fr = |n: u64| Fr::from_str(&alloc::format!("{}", n)).unwrap();
    let i_of = |pairs: &[(G1, G2)]| witness(&pairing_miller_loop(pairs)).1;
    for (a, b, i) in [(2, 3, 0), (2, 5, 1), (2, 2, 2)] {
        assert_eq!(i_of(&[(p * fr(a), q * fr(b)), (-(p * fr(a * b)), q)]), i);
    }
    assert_eq!(
        i_of(&[(p * fr(5), q * fr(7)), (-(p * fr(7)), q * fr(5))]),
        2
    );
    assert_eq!(i_of(&[(p, q), (-p, q)]), 2);
}

fn answer_with(c: &Fq12, i: u8) -> Vec<u8> {
    [&[1, i][..], &c.to_bytes()[..]].concat()
}

fn panics(f: Fq12, answer: Vec<u8>) -> bool {
    std::panic::catch_unwind(move || f.final_exponentiation_is_one_given(&answer)).is_err()
}

/// The zkVM's side of the hook, fed the answers a host could give: a witness that holds says 1;
/// "none" computes the final exponentiation; a witness that fails its check, or an answer that
/// is neither, panics. No answer makes an element whose final exponentiation is not 1 pass.
#[test]
fn the_zkvm_takes_the_hosts_answer_as_it_should() {
    let rng = &mut rng();
    let (h, lambda) = (h(), lambda());
    let l = &h / 27u8;
    for _ in 0..3 {
        let f = residue(rng);
        let (c, i) = witness(&f);
        assert!(f.final_exponentiation_is_one_given(&answer_with(&c, i)));
        assert!(f.final_exponentiation_is_one_given(&[0]));
        assert!(panics(f, answer_with(&c, (i + 1) % 3)));
        assert!(panics(f, answer_with(&c, (i + 2) % 3)));
        assert!(panics(f, answer_with(&(c * roots()[1]), i)));
        assert!(panics(f, answer_with(&(c + Fq12::one()), i)));
        assert!(panics(f, answer_with(&Fq12::zero(), i)));
        assert!(panics(f, alloc::vec![]));
        assert!(panics(f, alloc::vec![1]));
        assert!(panics(f, alloc::vec![2]));
        assert!(panics(f, alloc::vec![0, 0]));

        let g = Fq12::random(rng);
        assert!(!final_exponentiation_is_one(&g));
        assert!(!g.final_exponentiation_is_one_given(&[0]));
        // What the host's formulas give for `g`, `g` itself, 1, and the witness of `f`.
        let from_formulas = pow(&g, &(inverse_mod(&lambda, &l) % &h));
        for j in 0..3 {
            for made_up in [from_formulas, g, Fq12::one(), c] {
                assert!(panics(g, answer_with(&made_up, j)));
            }
        }
    }
}

/// `pairing_check`, and the zkVM's side with an honest host's answer, against `pairing_batch`
/// compared with 1: random products of one to four pairings, made to be 1 and not.
#[test]
fn random_products_agree_with_the_batch() {
    let rng = &mut rng();
    for n in 1..=4 {
        for holds in [false, true] {
            if holds && n == 1 {
                continue;
            }
            let mut pairs: Vec<(G1, G2)> = Vec::new();
            let mut sum = Fr::zero();
            for _ in 0..n - usize::from(holds) {
                let (a, b) = (Fr::random(rng), Fr::random(rng));
                pairs.push((G1::one() * a, G2::one() * b));
                sum += a * b;
            }
            if holds {
                pairs.push((-(G1::one() * sum), G2::one()));
            }
            assert_eq!(pairing_batch(&pairs) == Gt::one(), holds);
            assert_eq!(pairing_check(&pairs), holds);

            let f = pairing_miller_loop(&pairs);
            let answer = if holds {
                let (c, i) = witness(&f);
                answer_with(&c, i)
            } else {
                alloc::vec![0]
            };
            assert_eq!(f.final_exponentiation_is_one_given(&answer), holds);
        }
    }
}
