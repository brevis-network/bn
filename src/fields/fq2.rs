use crate::arith::{U256, U512};
use crate::fields::{const_fq, FieldElement, Fq};
use bytemuck::{AnyBitPattern, NoUninit};
use core::cmp::Ordering;
use core::ops::{Add, Div, Mul, Neg, Sub};
use rand::Rng;

use super::Sqrt;

#[cfg(any(target_os = "zkvm", test))]
use super::fp::{hook_request, hook_value};
#[cfg(any(target_os = "zkvm", test))]
use alloc::vec::Vec;

#[cfg(target_os = "zkvm")]
use {
    bytemuck::{cast_mut, cast_ref},
    pico_patch_libs::io::{read_vec, write, FD_FP2_INV, FD_FP2_SQRT},
};

#[inline]
fn fq_non_residue() -> Fq {
    // (q - 1) is a quadratic nonresidue in Fq
    // 21888242871839275222246405745257275088696311157297823662689037894645226208582
    const_fq([
        0x3c208c16d87cfd46,
        0x97816a916871ca8d,
        0xb85045b68181585d,
        0x30644e72e131a029,
    ])
}

#[inline]
pub const fn fq2_nonresidue() -> Fq2 {
    Fq2::new(
        Fq::from_raw_unchecked(U256::from_raw_unchecked([9, 0])),
        Fq::from_raw_unchecked(U256::from_raw_unchecked([1, 0])),
    )
}

#[derive(Copy, Clone, Debug, PartialEq, Eq, NoUninit, AnyBitPattern)]
#[repr(C)]
pub struct Fq2 {
    c0: Fq,
    c1: Fq,
}

impl Fq2 {
    pub const fn new(c0: Fq, c1: Fq) -> Self {
        Fq2 { c0, c1 }
    }

    pub fn scale(&self, by: Fq) -> Self {
        Fq2 {
            c0: self.c0 * by,
            c1: self.c1 * by,
        }
    }

    #[inline]
    pub fn mul_by_nonresidue_inp(&mut self) {
        #[cfg(target_os = "zkvm")]
        {
            self.mul_inp(&fq2_nonresidue());
        }
        #[cfg(not(target_os = "zkvm"))]
        {
            *self = *self * fq2_nonresidue();
        }
    }

    #[inline]
    pub fn mul_by_nonresidue(&self) -> Self {
        #[cfg(target_os = "zkvm")]
        {
            let mut res = *self;
            res.mul_inp(&fq2_nonresidue());
            res
        }
        #[cfg(not(target_os = "zkvm"))]
        {
            *self * fq2_nonresidue()
        }
    }

    pub fn frobenius_map(&self, power: usize) -> Self {
        if power % 2 == 0 {
            *self
        } else {
            Fq2 {
                c0: self.c0,
                c1: self.c1 * fq_non_residue(),
            }
        }
    }

    pub fn real(&self) -> &Fq {
        &self.c0
    }

    pub fn imaginary(&self) -> &Fq {
        &self.c1
    }

    #[cfg(not(target_os = "zkvm"))]
    fn cpu_add(self, other: Fq2) -> Fq2 {
        Fq2 {
            c0: self.c0.cpu_add(other.c0),
            c1: self.c1.cpu_add(other.c1),
        }
    }

    #[cfg(not(target_os = "zkvm"))]
    fn cpu_mul(self, other: Fq2) -> Fq2 {
        // Devegili OhEig Scott Dahab
        //     Multiplication and Squaring on Pairing-Friendly Fields.pdf
        //     Section 3 (Karatsuba)

        let aa = self.c0.cpu_mul(other.c0);
        let bb = self.c1.cpu_mul(other.c1);

        Fq2 {
            c0: bb.cpu_mul(fq_non_residue()).cpu_add(aa),
            c1: (self.c0.cpu_add(self.c1))
                .cpu_mul(other.c0.cpu_add(other.c1))
                .cpu_sub(aa)
                .cpu_sub(bb),
        }
    }

    #[cfg(not(target_os = "zkvm"))]
    fn cpu_sub(self, other: Fq2) -> Fq2 {
        Fq2 {
            c0: self.c0.cpu_sub(other.c0),
            c1: self.c1.cpu_sub(other.c1),
        }
    }

    #[cfg(not(target_os = "zkvm"))]
    fn cpu_neg(self) -> Fq2 {
        Fq2 {
            c0: self.c0.cpu_neg(),
            c1: self.c1.cpu_neg(),
        }
    }

    #[inline]
    pub(crate) fn add_inp(&mut self, other: &Fq2) {
        #[cfg(target_os = "zkvm")]
        {
            let lhs = cast_mut::<Fq2, [u64; 8]>(self);
            let rhs = cast_ref::<Fq2, [u64; 8]>(&other);
            unsafe {
                pico_patch_libs::syscall_bn254_fp2_addmod(lhs.as_mut_ptr(), rhs.as_ptr());
            }
        }
        #[cfg(not(target_os = "zkvm"))]
        {
            *self = self.cpu_add(*other);
        }
    }

    #[inline]
    pub(crate) fn sub_inp(&mut self, other: &Fq2) {
        #[cfg(target_os = "zkvm")]
        {
            let lhs = cast_mut::<Fq2, [u64; 8]>(self);
            let rhs = cast_ref::<Fq2, [u64; 8]>(&other);
            unsafe {
                pico_patch_libs::syscall_bn254_fp2_submod(lhs.as_mut_ptr(), rhs.as_ptr());
            }
        }
        #[cfg(not(target_os = "zkvm"))]
        {
            *self = self.cpu_sub(*other);
        }
    }

    #[inline]
    pub(crate) fn mul_inp(&mut self, other: &Fq2) {
        #[cfg(target_os = "zkvm")]
        {
            let lhs = cast_mut::<Fq2, [u64; 8]>(self);
            let rhs = cast_ref::<Fq2, [u64; 8]>(&other);
            unsafe {
                pico_patch_libs::syscall_bn254_fp2_mulmod(lhs.as_mut_ptr(), rhs.as_ptr());
            }
        }
        #[cfg(not(target_os = "zkvm"))]
        {
            *self = self.cpu_mul(*other);
        }
    }

    #[inline]
    pub fn square_inp(&mut self) {
        #[cfg(target_os = "zkvm")]
        {
            let lhs = cast_mut::<Fq2, [u64; 8]>(self);
            unsafe {
                pico_patch_libs::syscall_bn254_fp2_mulmod(lhs.as_mut_ptr(), lhs.as_ptr());
            }
        }
        #[cfg(not(target_os = "zkvm"))]
        {
            *self = self.cpu_mul(*self);
        }
    }

    #[inline]
    pub fn double_inp(&mut self) {
        #[cfg(target_os = "zkvm")]
        {
            let lhs = cast_mut::<Fq2, [u64; 8]>(self);
            unsafe {
                pico_patch_libs::syscall_bn254_fp2_addmod(lhs.as_mut_ptr(), lhs.as_ptr());
            }
        }
        #[cfg(not(target_os = "zkvm"))]
        {
            *self = self.cpu_add(*self);
        }
    }
}

impl FieldElement for Fq2 {
    fn zero() -> Self {
        Fq2 {
            c0: Fq::zero(),
            c1: Fq::zero(),
        }
    }

    fn one() -> Self {
        Fq2 {
            c0: Fq::one(),
            c1: Fq::zero(),
        }
    }

    fn random<R: Rng>(rng: &mut R) -> Self {
        Fq2 {
            c0: Fq::random(rng),
            c1: Fq::random(rng),
        }
    }

    fn is_zero(&self) -> bool {
        self.c0.is_zero() && self.c1.is_zero()
    }

    fn squared(&self) -> Self {
        // Devegili OhEig Scott Dahab
        //     Multiplication and Squaring on Pairing-Friendly Fields.pdf
        //     Section 3 (Complex squaring)

        let mut out = *self;
        out.square_inp();
        out
    }

    fn inverse(self) -> Option<Self> {
        // "High-Speed Software Implementation of the Optimal Ate Pairing
        // over Barreto–Naehrig Curves"; Algorithm 8

        if self.is_zero() {
            return None;
        }

        #[cfg(target_os = "zkvm")]
        {
            // The host computes the inverse; the block only builds the request.
            pico_patch_libs::unconstrained! {
                write(FD_FP2_INV, &self.inverse_hook_request());
            }

            Some(self.inverse_from_hint(&read_vec()))
        }

        #[cfg(not(target_os = "zkvm"))]
        self.cpu_inverse()
    }
}

impl Mul for Fq2 {
    type Output = Fq2;

    #[allow(unused_mut)]
    fn mul(mut self, other: Fq2) -> Fq2 {
        #[cfg(target_os = "zkvm")]
        {
            self.mul_inp(&other);
            self
        }
        #[cfg(not(target_os = "zkvm"))]
        {
            // Devegili OhEig Scott Dahab
            //     Multiplication and Squaring on Pairing-Friendly Fields.pdf
            //     Section 3 (Karatsuba)

            let aa = self.c0 * other.c0;
            let bb = self.c1 * other.c1;

            Fq2 {
                c0: bb * fq_non_residue() + aa,
                c1: (self.c0 + self.c1) * (other.c0 + other.c1) - aa - bb,
            }
        }
    }
}

impl Div for Fq2 {
    type Output = Fq2;

    fn div(self, rhs: Self) -> Self::Output {
        self * rhs
            .inverse()
            .expect("Failed to compute the inverse of the divisor")
    }
}

impl Sub for Fq2 {
    type Output = Fq2;

    /// Through `sub_inp`, which in the zkVM is one precompile call for both coefficients.
    fn sub(mut self, other: Fq2) -> Fq2 {
        self.sub_inp(&other);
        self
    }
}

impl Add for Fq2 {
    type Output = Fq2;

    /// Through `add_inp`, which in the zkVM is one precompile call for both coefficients.
    fn add(mut self, other: Fq2) -> Fq2 {
        self.add_inp(&other);
        self
    }
}

impl Neg for Fq2 {
    type Output = Fq2;

    /// As `0 - self`, which in the zkVM is one precompile call for both coefficients.
    fn neg(self) -> Fq2 {
        let mut negated = Fq2::zero();
        negated.sub_inp(&self);
        negated
    }
}

/// `Fq2` elements are ordered lexicographically.
impl Ord for Fq2 {
    fn cmp(&self, other: &Self) -> Ordering {
        match self.c1.cmp(&other.c1) {
            Ordering::Greater => Ordering::Greater,
            Ordering::Less => Ordering::Less,
            Ordering::Equal => self.c0.cmp(&other.c0),
        }
    }
}

impl PartialOrd for Fq2 {
    fn partial_cmp(&self, other: &Self) -> Option<Ordering> {
        Some(self.cmp(other))
    }
}

lazy_static::lazy_static! {
    static ref FQ: U256 = U256::from([
        0x3c208c16d87cfd47,
        0x97816a916871ca8d,
        0xb85045b68181585d,
        0x30644e72e131a029
    ]);
}

#[cfg(not(target_os = "zkvm"))]
lazy_static::lazy_static! {
    static ref FQ_MINUS3_DIV4: Fq =
        Fq::new(3.into()).expect("3 is a valid field element and static; qed").cpu_neg().cpu_mul(
        Fq::new(4.into()).expect("4 is a valid field element and static; qed").cpu_inverse()
        .expect("4 has inverse in Fq and is static; qed"));

    static ref FQ_MINUS1_DIV2: Fq =
        Fq::new(1.into()).expect("1 is a valid field element and static; qed").cpu_neg().cpu_mul(
        Fq::new(2.into()).expect("2 is a valid field element and static; qed").cpu_inverse()
            .expect("2 has inverse in Fq and is static; qed"));
}

impl Fq2 {
    pub fn i() -> Fq2 {
        Fq2::new(Fq::zero(), Fq::one())
    }

    #[cfg(not(target_os = "zkvm"))]
    fn cpu_pow(&self, by: U256) -> Self {
        let mut res = Self::one();

        for i in by.bits() {
            res = res.cpu_mul(res);
            if i {
                res = res.cpu_mul(*self);
            }
        }
        res
    }

    #[cfg(not(target_os = "zkvm"))]
    fn cpu_inverse(self) -> Option<Self> {
        // "High-Speed Software Implementation of the Optimal Ate Pairing
        // over Barreto–Naehrig Curves"; Algorithm 8

        let x = self
            .c0
            .cpu_mul(self.c0)
            .cpu_sub((self.c1.cpu_mul(self.c1)).cpu_mul(fq_non_residue()))
            .cpu_inverse()
            .map(|t| Fq2 {
                c0: self.c0.cpu_mul(t),
                c1: (self.c1.cpu_mul(t)).cpu_neg(),
            });
        x
    }

    #[cfg(not(target_os = "zkvm"))]
    fn cpu_sqrt(&self) -> Option<Self> {
        let a1 = self.cpu_pow((*FQ_MINUS3_DIV4).into());
        let a1a = a1.cpu_mul(*self);
        let alpha = a1.cpu_mul(a1a);
        let a0 = alpha.cpu_pow(*FQ).cpu_mul(alpha);

        if a0 == Fq2::one().cpu_neg() {
            return None;
        }

        if alpha == Fq2::one().cpu_neg() {
            Some(Self::i().cpu_mul(a1a))
        } else {
            let b = (alpha.cpu_add(Fq2::one())).cpu_pow((*FQ_MINUS1_DIV2).into());
            Some(b.cpu_mul(a1a))
        }
    }

    /// The element from eight little-endian words: those of `c0`, then those of `c1`, low word
    /// first. `None` if a coefficient is not below the modulus.
    pub(crate) fn from_le_words(words: &[u64]) -> Option<Self> {
        let coefficient = |w: &[u64]| {
            Fq::new(U256([
                w[0] as u128 | (w[1] as u128) << 64,
                w[2] as u128 | (w[3] as u128) << 64,
            ]))
        };
        Some(Fq2::new(
            coefficient(&words[0..4])?,
            coefficient(&words[4..8])?,
        ))
    }

    /// `c0 || c1`, each big-endian in 32 bytes.
    #[cfg(any(target_os = "zkvm", test))]
    pub(crate) fn to_be_bytes(self) -> [u8; 64] {
        let mut bytes = [0u8; 64];
        U256::from(self.c0)
            .to_big_endian(&mut bytes[..32])
            .expect("a coefficient is 32 bytes long");
        U256::from(self.c1)
            .to_big_endian(&mut bytes[32..])
            .expect("a coefficient is 32 bytes long");
        bytes
    }

    /// The request both `Fq2` hooks start with: `c0`, `c1`, then the modulus.
    #[cfg(any(target_os = "zkvm", test))]
    fn inverse_hook_request(&self) -> Vec<u8> {
        hook_request(&[self.c0.into(), self.c1.into(), Fq::modulus()])
    }

    /// A non-square, which the square-root hook needs: for an element with no root it answers
    /// with a root of the element times this.
    #[cfg(any(target_os = "zkvm", test))]
    fn sqrt_nqr() -> Fq2 {
        Fq2::new(Fq::new(2_u64.into()).unwrap(), Fq::one())
    }

    /// The square-root hook's request: `c0`, `c1`, the modulus, then [`Self::sqrt_nqr`].
    #[cfg(any(target_os = "zkvm", test))]
    fn sqrt_hook_request(&self) -> Vec<u8> {
        let nqr = Self::sqrt_nqr();

        hook_request(&[
            self.c0.into(),
            self.c1.into(),
            Fq::modulus(),
            nqr.c0.into(),
            nqr.c1.into(),
        ])
    }

    /// The element an `Fq2` hook answers with: `c0 || c1`, each big-endian and canonical.
    #[cfg(any(target_os = "zkvm", test))]
    fn from_hook_answer(answer: &[u8]) -> Self {
        assert_eq!(answer.len(), 64, "an Fq2 hook answers with 64 bytes");

        let coefficient = |bytes: &[u8]| {
            Fq::new(hook_value(bytes)).expect("an Fq2 hook answers with canonical coefficients")
        };

        Fq2::new(coefficient(&answer[..32]), coefficient(&answer[32..]))
    }

    /// The inverse of this element, which is not zero, from the host's answer. The host is not
    /// trusted with it.
    #[cfg(any(target_os = "zkvm", test))]
    fn inverse_from_hint(self, answer: &[u8]) -> Self {
        let inv = Self::from_hook_answer(answer);

        assert!(inv * self == Fq2::one(), "Invalid hint for inverse");

        inv
    }

    /// The result of `sqrt` for an element that is not zero, from the hook's answer: with a
    /// status of 1, a root of the element, and with a status of 0, a root of the element times
    /// [`Self::sqrt_nqr`], which shows that the element has none. The answer is the prover's to
    /// choose: one that does not prove its claim panics, and so does a status that is neither 0
    /// nor 1.
    #[cfg(any(target_os = "zkvm", test))]
    fn sqrt_from_hint(&self, status: &[u8], answer: &[u8]) -> Option<Self> {
        assert!(
            status.len() == 1,
            "the square-root hook answers with a status of one byte"
        );
        let root = Self::from_hook_answer(answer);

        match status[0] {
            1 => {
                assert!(
                    root * root == *self,
                    "Invalid hint for sqrt: not a square root"
                );

                Some(root)
            }
            0 => {
                // A root that shows a non-square is never zero.
                assert!(!root.is_zero(), "Invalid hint for sqrt: zero shows nothing");
                assert!(
                    root * root == *self * Self::sqrt_nqr(),
                    "Invalid hint for sqrt: no proof that the element is not a square"
                );

                None
            }
            _ => panic!("Invalid hint for sqrt: the status is neither 0 nor 1"),
        }
    }

    pub fn sqrt(&self) -> Option<Self> {
        #[cfg(target_os = "zkvm")]
        {
            if self.is_zero() {
                return Some(Self::zero());
            }

            // The host computes the root; the block only builds the request.
            pico_patch_libs::unconstrained! {
                write(FD_FP2_SQRT, &self.sqrt_hook_request());
            }

            // The hook answers with a status, then a root.
            let status = read_vec();
            let root = read_vec();

            self.sqrt_from_hint(&status, &root)
        }

        #[cfg(not(target_os = "zkvm"))]
        self.cpu_sqrt()
    }

    pub fn to_u512(self) -> U512 {
        let c0: U256 = (*self.real()).into();
        let c1: U256 = (*self.imaginary()).into();

        U512::new(&c1, &c0, &FQ)
    }
}

impl Sqrt for Fq2 {
    fn sqrt(&self) -> Option<Self> {
        self.sqrt()
    }
}

#[test]
fn sqrt_fq2() {
    // from zcash test_proof.cpp
    let x1 = Fq2::new(
        Fq::from_str(
            "12844195307879678418043983815760255909500142247603239203345049921980497041944",
        )
        .unwrap(),
        Fq::from_str(
            "7476417578426924565731404322659619974551724117137577781074613937423560117731",
        )
        .unwrap(),
    );

    let x2 = Fq2::new(
        Fq::from_str(
            "3345897230485723946872934576923485762803457692345760237495682347502347589474",
        )
        .unwrap(),
        Fq::from_str(
            "1234912378405347958234756902345768290345762348957605678245967234857634857676",
        )
        .unwrap(),
    );

    assert_eq!(x2.sqrt().unwrap(), x1);

    // i is sqrt(-1)
    assert_eq!(Fq2::one().neg().sqrt().unwrap(), Fq2::i(),);

    // no sqrt for (1 + 2i)
    assert!(
        Fq2::new(Fq::from_str("1").unwrap(), Fq::from_str("2").unwrap())
            .sqrt()
            .is_none()
    );
}

#[test]
fn test_fq2_nqr() {
    let nqr = Fq2::new(Fq::new(2_u64.into()).unwrap(), Fq::one());
    assert_eq!(nqr.sqrt(), None);

    for _ in 0..100 {
        // With probability 1/2, a random element is a non-quadratic residue
        let random = Fq2::random(&mut rand::thread_rng());

        if random.sqrt().is_none() {
            let has_root = random * nqr;

            // The product of two non-quadratic residues is a quadratic residue
            assert!(has_root.sqrt().is_some());
        }
    }
}

/// 3 + 5u, which is a square.
#[cfg(test)]
fn three_plus_five_u() -> Fq2 {
    Fq2::new(Fq::from_str("3").unwrap(), Fq::from_str("5").unwrap())
}

/// An element as an `Fq2` hook answers with it.
#[cfg(test)]
fn hook_answer(x: Fq2) -> Vec<u8> {
    hook_request(&[x.c0.into(), x.c1.into()])[4..].to_vec()
}

#[test]
fn test_hook_requests() {
    let request = three_plus_five_u().inverse_hook_request();

    assert_eq!(request.len(), 4 + 3 * 32);
    assert_eq!(request[..4], [0, 0, 0, 32]);
    assert_eq!(request[4..35], [0; 31]);
    assert_eq!(request[35], 3);
    assert_eq!(request[36..67], [0; 31]);
    assert_eq!(request[67], 5);
    assert_eq!(hook_value(&request[68..]), Fq::modulus());

    // The same, then 2 + u.
    let sqrt_request = three_plus_five_u().sqrt_hook_request();

    assert_eq!(sqrt_request.len(), 4 + 5 * 32);
    assert_eq!(sqrt_request[..100], request);
    assert_eq!(sqrt_request[100..131], [0; 31]);
    assert_eq!(sqrt_request[131], 2);
    assert_eq!(sqrt_request[132..163], [0; 31]);
    assert_eq!(sqrt_request[163], 1);
}

#[test]
fn test_from_hook_answer() {
    let mut answer = [0u8; 64];
    answer[31] = 3;
    answer[63] = 5;

    assert_eq!(Fq2::from_hook_answer(&answer), three_plus_five_u());
    assert_eq!(hook_answer(three_plus_five_u()), answer);
}

#[test]
#[should_panic(expected = "an Fq2 hook answers with 64 bytes")]
fn test_from_short_hook_answer() {
    Fq2::from_hook_answer(&[0; 63]);
}

#[test]
#[should_panic(expected = "an Fq2 hook answers with 64 bytes")]
fn test_from_long_hook_answer() {
    Fq2::from_hook_answer(&[0; 65]);
}

#[test]
#[should_panic(expected = "an Fq2 hook answers with canonical coefficients")]
fn test_from_non_canonical_hook_answer() {
    // c0 = q
    let answer = hook_request(&[Fq::modulus(), 5u64.into()]);

    Fq2::from_hook_answer(&answer[4..]);
}

#[test]
fn test_inverse_from_hint() {
    for a in [Fq2::one(), Fq2::i(), three_plus_five_u()] {
        let inv = a.inverse().unwrap();

        assert_eq!(a.inverse_from_hint(&hook_answer(inv)), inv);
    }
}

#[test]
#[should_panic(expected = "Invalid hint for inverse")]
fn test_inverse_from_wrong_hint() {
    let a = three_plus_five_u();

    a.inverse_from_hint(&hook_answer(a));
}

// `a * b = 1 + u` agrees with one in `c0` only, and `a * b = 2` in `c1` only.

#[test]
#[should_panic(expected = "Invalid hint for inverse")]
fn test_inverse_from_hint_that_is_right_in_c0_only() {
    let a = three_plus_five_u();
    let b = a.inverse().unwrap() * (Fq2::one() + Fq2::i());

    a.inverse_from_hint(&hook_answer(b));
}

#[test]
#[should_panic(expected = "Invalid hint for inverse")]
fn test_inverse_from_hint_that_is_right_in_c1_only() {
    let a = three_plus_five_u();
    let b = a.inverse().unwrap() * (Fq2::one() + Fq2::one());

    a.inverse_from_hint(&hook_answer(b));
}

/// The host's hook is tested to give these roots, in `pico-vm`'s `hook::tests`. They are the
/// roots this crate computes in software, so `sqrt` returns the same value on either path.
#[test]
fn test_sqrt_gives_the_roots_the_hook_gives() {
    let x = three_plus_five_u();

    assert_eq!((x * x).sqrt().unwrap(), -x);
    assert_eq!(Fq2::one().neg().sqrt().unwrap(), Fq2::i());
}

#[test]
fn test_sqrt_from_hint() {
    let x = three_plus_five_u();
    let square = x * x;

    assert_eq!(square.sqrt_from_hint(&[1], &hook_answer(x)), Some(x));
    assert_eq!(square.sqrt_from_hint(&[1], &hook_answer(-x)), Some(-x));

    // 2 + u is not a square, and 2 + u is a root of its own square.
    let nqr = Fq2::sqrt_nqr();

    assert_eq!(nqr.sqrt(), None);
    assert_eq!(nqr.sqrt_from_hint(&[0], &hook_answer(nqr)), None);
}

#[test]
#[should_panic(expected = "Invalid hint for sqrt: not a square root")]
fn test_sqrt_from_wrong_hint() {
    let x = three_plus_five_u();

    (x * x).sqrt_from_hint(&[1], &hook_answer(Fq2::one()));
}

#[cfg(test)]
fn small(c0: i64, c1: i64) -> Fq2 {
    let fq = |x: i64| {
        let abs = Fq::new(x.unsigned_abs().into()).unwrap();
        if x < 0 {
            -abs
        } else {
            abs
        }
    };

    Fq2::new(fq(c0), fq(c1))
}

// (3 + 5u)^2 = -16 + 30u. (4u)^2 = -16 agrees with it in `c0` only, and (5 + 3u)^2 = 16 + 30u in
// `c1` only.

#[test]
#[should_panic(expected = "Invalid hint for sqrt: not a square root")]
fn test_sqrt_from_hint_whose_square_is_right_in_c0_only() {
    let x = three_plus_five_u();
    assert_eq!(x * x, small(-16, 30));
    assert_eq!(small(0, 4) * small(0, 4), small(-16, 0));

    (x * x).sqrt_from_hint(&[1], &hook_answer(small(0, 4)));
}

#[test]
#[should_panic(expected = "Invalid hint for sqrt: not a square root")]
fn test_sqrt_from_hint_whose_square_is_right_in_c1_only() {
    let x = three_plus_five_u();
    assert_eq!(small(5, 3) * small(5, 3), small(16, 30));

    (x * x).sqrt_from_hint(&[1], &hook_answer(small(5, 3)));
}

// The same for the proof that 2 + u is not a square, which is a root of (2 + u)^2 = 3 + 4u:
// (2 - u)^2 = 3 - 4u, and (1 + 2u)^2 = -3 + 4u.

#[test]
#[should_panic(expected = "no proof that the element is not a square")]
fn test_sqrt_from_proof_of_a_non_square_that_is_right_in_c0_only() {
    let nqr = Fq2::sqrt_nqr();
    assert_eq!(nqr * nqr, small(3, 4));
    assert_eq!(small(2, -1) * small(2, -1), small(3, -4));

    nqr.sqrt_from_hint(&[0], &hook_answer(small(2, -1)));
}

#[test]
#[should_panic(expected = "no proof that the element is not a square")]
fn test_sqrt_from_proof_of_a_non_square_that_is_right_in_c1_only() {
    let nqr = Fq2::sqrt_nqr();
    assert_eq!(small(1, 2) * small(1, 2), small(-3, 4));

    nqr.sqrt_from_hint(&[0], &hook_answer(small(1, 2)));
}

/// 2 + u is a root of its own square, not of itself.
#[test]
#[should_panic(expected = "Invalid hint for sqrt: not a square root")]
fn test_sqrt_from_hint_that_calls_a_non_square_a_square() {
    let nqr = Fq2::sqrt_nqr();

    nqr.sqrt_from_hint(&[1], &hook_answer(nqr));
}

#[test]
#[should_panic(expected = "no proof that the element is not a square")]
fn test_sqrt_from_hint_that_calls_a_square_a_non_square() {
    let x = three_plus_five_u();

    (x * x).sqrt_from_hint(&[0], &hook_answer(x));
}

#[test]
#[should_panic(expected = "Invalid hint for sqrt: zero shows nothing")]
fn test_sqrt_from_zero_hint_that_calls_a_square_a_non_square() {
    let x = three_plus_five_u();

    (x * x).sqrt_from_hint(&[0], &hook_answer(Fq2::zero()));
}

/// Zero is a root of zero times anything.
#[test]
#[should_panic(expected = "Invalid hint for sqrt: zero shows nothing")]
fn test_sqrt_from_hint_that_calls_zero_a_non_square() {
    Fq2::zero().sqrt_from_hint(&[0], &hook_answer(Fq2::zero()));
}

// A true root with a status that is not one byte.

#[test]
#[should_panic(expected = "the square-root hook answers with a status of one byte")]
fn test_sqrt_from_hint_without_status() {
    let x = three_plus_five_u();

    (x * x).sqrt_from_hint(&[], &hook_answer(x));
}

#[test]
#[should_panic(expected = "the square-root hook answers with a status of one byte")]
fn test_sqrt_from_hint_with_two_status_bytes() {
    let x = three_plus_five_u();

    (x * x).sqrt_from_hint(&[1, 1], &hook_answer(x));
}

// A true root with a status that is neither 0 nor 1.

#[test]
#[should_panic(expected = "Invalid hint for sqrt: the status is neither 0 nor 1")]
fn test_sqrt_from_hint_with_status_2() {
    let x = three_plus_five_u();

    (x * x).sqrt_from_hint(&[2], &hook_answer(x));
}

#[test]
#[should_panic(expected = "Invalid hint for sqrt: the status is neither 0 nor 1")]
fn test_sqrt_from_hint_with_status_255() {
    let x = three_plus_five_u();

    (x * x).sqrt_from_hint(&[255], &hook_answer(x));
}

#[test]
fn test_operators_work_per_coefficient() {
    let fq = |s| Fq::from_str(s).unwrap();
    // Small coefficients, and the largest, for sums that wrap around the modulus.
    let largest = -Fq::one();
    let elements = [
        Fq2::zero(),
        Fq2::one(),
        Fq2::new(fq("3"), fq("5")),
        Fq2::new(largest, fq("2")),
        Fq2::new(fq("7"), largest),
        Fq2::new(largest, largest),
    ];

    for a in elements {
        for b in elements {
            assert_eq!(a + b, Fq2::new(a.c0 + b.c0, a.c1 + b.c1));
            assert_eq!(a - b, Fq2::new(a.c0 - b.c0, a.c1 - b.c1));
        }
        assert_eq!(-a, Fq2::new(-a.c0, -a.c1));
    }
}
