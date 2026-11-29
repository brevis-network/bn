use crate::arith::{U256, U512};
use crate::fields::FieldElement;
use alloc::vec::Vec;
use bytemuck::{AnyBitPattern, NoUninit};
use core::ops::{Add, AddAssign, Div, DivAssign, Mul, MulAssign, Neg, Sub, SubAssign};
use rand::Rng;

use super::Sqrt;

#[cfg(target_os = "zkvm")]
use {
    bytemuck::{cast, cast_mut, cast_ref},
    pico_patch_libs::io::{read_vec, write, FD_FP_INV, FD_FP_SQRT},
};

/// A request for one of the host's field hooks: the length of a value, then the values, each
/// big-endian. It issues no syscall of its own: inside an unconstrained block only the write that
/// sends the request is allowed.
#[cfg(any(target_os = "zkvm", test))]
pub(super) fn hook_request(values: &[U256]) -> Vec<u8> {
    let mut request = Vec::with_capacity(4 + 32 * values.len());
    request.extend_from_slice(&32u32.to_be_bytes());
    for value in values {
        let mut bytes = [0u8; 32];
        value
            .to_big_endian(&mut bytes)
            .expect("a value is 32 bytes long");
        request.extend_from_slice(&bytes);
    }
    request
}

/// A value from a field hook's answer: 32 bytes, big-endian.
#[cfg(any(target_os = "zkvm", test))]
pub(super) fn hook_value(bytes: &[u8]) -> U256 {
    assert_eq!(bytes.len(), 32, "a field hook answers with 32-byte values");

    U256::from_slice(bytes).expect("a value is 32 bytes long")
}

#[derive(Copy, Clone, PartialEq, Eq, Debug, NoUninit, AnyBitPattern)]
#[repr(C)]
pub struct Fr(pub(crate) U256);

impl From<Fr> for U256 {
    #[inline]
    fn from(a: Fr) -> Self {
        a.0
    }
}

impl Fr {
    #[inline]
    #[allow(dead_code)]
    pub(crate) fn to_mont(self) -> U256 {
        let mut res = self.0;
        res.mul(
            &U256::from([
                0xac96341c4ffffffb,
                0x36fc76959f60cd29,
                0x666ea36f7879462e,
                0xe0a77c19a07df2f,
            ]),
            &Self::modulus(),
        );
        res
    }

    #[inline]
    #[allow(dead_code)]
    pub(crate) fn from_mont(mont: &U256) -> Self {
        let mut res = U256::from([
            0xdc5ba0056db1194e,
            0x90ef5a9e111ec87,
            0xc8260de4aeb85d5d,
            0x15ebf95182c5551c,
        ]);
        res.mul(mont, &Self::modulus());
        Self(res)
    }

    /// Convert from decimal string
    pub fn from_str(s: &str) -> Option<Self> {
        let ints: Vec<_> = {
            let mut acc = Self::zero();
            (0..11)
                .map(|_| {
                    let tmp = acc;
                    acc = acc + Self::one();
                    tmp
                })
                .collect()
        };

        let mut res = Self::zero();
        for c in s.chars() {
            match c.to_digit(10) {
                Some(d) => {
                    res = res * ints[10];
                    res = res + ints[d as usize];
                }
                None => {
                    return None;
                }
            }
        }

        Some(res)
    }

    /// Converts a U256 to an Fp so long as it's below the modulus.
    pub fn new(a: U256) -> Option<Self> {
        if a < U256::from([
            0x43e1f593f0000001,
            0x2833e84879b97091,
            0xb85045b68181585d,
            0x30644e72e131a029,
        ]) {
            Some(Fr(a))
        } else {
            None
        }
    }

    /// Converts a U256 to an Fr regardless of modulus.
    pub fn new_mul_factor(a: U256) -> Self {
        let mut res = a;
        res.mul(&U256::one(), &Self::modulus());
        Fr(res)
    }

    pub fn interpret(buf: &[u8; 64]) -> Self {
        Fr::new(
            U512::interpret(buf)
                .divrem(&U256::from([
                    0x43e1f593f0000001,
                    0x2833e84879b97091,
                    0xb85045b68181585d,
                    0x30644e72e131a029,
                ]))
                .1,
        )
        .unwrap()
    }

    /// Returns the modulus
    #[inline]
    #[allow(dead_code)]
    pub fn modulus() -> U256 {
        U256::from([
            0x43e1f593f0000001,
            0x2833e84879b97091,
            0xb85045b68181585d,
            0x30644e72e131a029,
        ])
    }

    #[inline]
    #[allow(dead_code)]
    pub fn raw(&self) -> &U256 {
        unimplemented!("raw representation is not in Montgomery form")
    }

    pub fn set_bit(&mut self, bit: usize, to: bool) {
        self.0.set_bit(bit, to);
    }

    #[inline]
    #[cfg(not(target_os = "zkvm"))]
    pub(crate) fn cpu_mul(mut self, other: Fr) -> Fr {
        self.0.mul(&other.0, &Self::modulus());

        self
    }

    #[cfg(not(target_os = "zkvm"))]
    fn cpu_inverse(mut self) -> Option<Self> {
        if self.is_zero() {
            None
        } else {
            self.0.invert(&Self::modulus());
            Some(self)
        }
    }
}

impl Fr {
    /// The request for this element's inverse: the element, then the modulus.
    #[cfg(any(target_os = "zkvm", test))]
    fn inverse_hook_request(self) -> Vec<u8> {
        hook_request(&[self.0, Self::modulus()])
    }

    /// The inverse of this element, which is not zero, from the host's answer. The host is not
    /// trusted with it.
    #[cfg(any(target_os = "zkvm", test))]
    fn inverse_from_hint(self, answer: &[u8]) -> Self {
        let inv = Fr::new(hook_value(answer))
            .expect("the field-inverse hook answers with a canonical element");

        assert!(
            inv * self == Fr::one(),
            "Invalid hint supplied for Fr inverse"
        );

        inv
    }
}

impl FieldElement for Fr {
    #[inline]
    fn zero() -> Self {
        Fr(U256::from([0, 0, 0, 0]))
    }

    #[inline]
    fn one() -> Self {
        Fr(U256::from([1, 0, 0, 0]))
    }

    fn random<R: Rng>(rng: &mut R) -> Self {
        Fr(U256::random(rng, &Self::modulus()))
    }

    #[inline]
    fn is_zero(&self) -> bool {
        self.0.is_zero()
    }

    fn inverse(self) -> Option<Self> {
        if self.is_zero() {
            return None;
        }

        #[cfg(target_os = "zkvm")]
        {
            // The host computes the inverse; the block only builds the request.
            pico_patch_libs::unconstrained! {
                write(FD_FP_INV, &self.inverse_hook_request());
            }

            Some(self.inverse_from_hint(&read_vec()))
        }

        #[cfg(not(target_os = "zkvm"))]
        self.cpu_inverse()
    }
}

impl Add for Fr {
    type Output = Fr;

    #[inline]
    fn add(self, other: Fr) -> Fr {
        let mut result = self;
        result.add_assign(other);
        result
    }
}

impl AddAssign for Fr {
    #[inline]
    fn add_assign(&mut self, other: Fr) {
        self.0.add(&other.0, &Self::modulus());
    }
}

impl Sub for Fr {
    type Output = Fr;

    #[inline]
    fn sub(self, other: Fr) -> Fr {
        let mut result = self;
        result.sub_assign(other);
        result
    }
}

impl SubAssign for Fr {
    #[inline]
    fn sub_assign(&mut self, other: Fr) {
        self.0.sub(&other.0, &Self::modulus());
    }
}

impl Mul for Fr {
    type Output = Fr;

    #[inline]
    #[allow(unused_mut)]
    fn mul(self, other: Fr) -> Fr {
        let mut result = self;
        result.mul_assign(other);
        result
    }
}

impl MulAssign for Fr {
    #[inline]
    fn mul_assign(&mut self, other: Fr) {
        #[cfg(target_os = "zkvm")]
        {
            let mut result: [u64; 4] = [0u64; 4];
            let lhs = cast::<[u128; 2], [u64; 4]>(self.0 .0);
            let rhs = cast::<[u128; 2], [u64; 4]>(other.0 .0);
            let modulus = cast::<[u128; 2], [u64; 4]>(Fr::modulus().0);
            unsafe {
                pico_patch_libs::sys_bigint(
                    &mut result as *mut [u64; 4],
                    0,
                    &lhs as *const [u64; 4],
                    &rhs as *const [u64; 4],
                    &modulus as *const [u64; 4],
                );
                self.0 = U256::from(cast::<[u64; 4], [u64; 4]>(result));
            }
        }
        #[cfg(not(target_os = "zkvm"))]
        {
            *self = self.cpu_mul(other);
        }
    }
}

impl Neg for Fr {
    type Output = Fr;

    #[inline]
    fn neg(mut self) -> Fr {
        self.0.neg(&Self::modulus());

        self
    }
}

impl Div for Fr {
    type Output = Fr;

    #[inline]
    fn div(self, other: Fr) -> Fr {
        self * other.inverse().expect("division by zero")
    }
}

impl DivAssign for Fr {
    fn div_assign(&mut self, rhs: Self) {
        *self = *self / rhs;
    }
}

impl From<u64> for Fr {
    fn from(a: u64) -> Self {
        Fr(U256::from([a, 0, 0, 0]))
    }
}

#[derive(Copy, Clone, PartialEq, Eq, Debug, NoUninit, AnyBitPattern, Ord)]
#[repr(C)]
pub struct Fq(pub U256);

impl From<Fq> for U256 {
    #[inline]
    fn from(a: Fq) -> Self {
        a.0
    }
}

impl PartialOrd for Fq {
    fn partial_cmp(&self, other: &Self) -> Option<core::cmp::Ordering> {
        let lhs = self.0 .0;
        let rhs = other.0 .0;

        lhs.iter()
            .rev()
            .zip(rhs.iter().rev())
            .find_map(|(l, r)| match l.cmp(r) {
                core::cmp::Ordering::Equal => None,
                ord => Some(ord),
            })
    }
}

impl Fq {
    #[inline]
    #[allow(dead_code)]
    pub(crate) fn to_mont(self) -> U256 {
        let mut res = self.0;
        res.mul(
            &U256::from([
                0xd35d438dc58f0d9d,
                0xa78eb28f5c70b3d,
                0x666ea36f7879462c,
                0xe0a77c19a07df2f,
            ]),
            &Self::modulus(),
        );
        res
    }

    #[inline]
    #[allow(dead_code)]
    pub(crate) fn from_mont(mont: &U256) -> Self {
        let mut res = U256::from([
            0xed84884a014afa37,
            0xeb2022850278edf8,
            0xcf63e9cfb74492d9,
            0x2e67157159e5c639,
        ]);
        res.mul(mont, &Self::modulus());
        Self(res)
    }

    /// Convert from decimal string
    pub fn from_str(s: &str) -> Option<Self> {
        let ints: Vec<_> = {
            let mut acc = Self::zero();
            (0..11)
                .map(|_| {
                    let tmp = acc;
                    acc = acc + Self::one();
                    tmp
                })
                .collect()
        };

        let mut res = Self::zero();
        for c in s.chars() {
            match c.to_digit(10) {
                Some(d) => {
                    res = res * ints[10];
                    res = res + ints[d as usize];
                }
                None => {
                    return None;
                }
            }
        }

        Some(res)
    }

    /// Converts a U256 to an Fp so long as it's below the modulus.
    pub fn new(a: U256) -> Option<Self> {
        if a < U256::from([
            0x3c208c16d87cfd47,
            0x97816a916871ca8d,
            0xb85045b68181585d,
            0x30644e72e131a029,
        ]) {
            Some(Fq(a))
        } else {
            None
        }
    }

    pub const fn from_raw_unchecked(a: U256) -> Self {
        Fq(a)
    }

    /// Converts a U256 to an Fr regardless of modulus.
    pub fn new_mul_factor(a: U256) -> Self {
        let mut res = a;
        res.mul(&U256::one(), &Self::modulus());
        Fq(res)
    }

    pub fn interpret(buf: &[u8; 64]) -> Self {
        Fq::new(
            U512::interpret(buf)
                .divrem(&U256::from([
                    0x3c208c16d87cfd47,
                    0x97816a916871ca8d,
                    0xb85045b68181585d,
                    0x30644e72e131a029,
                ]))
                .1,
        )
        .unwrap()
    }

    /// Returns the modulus
    #[inline]
    #[allow(dead_code)]
    pub fn modulus() -> U256 {
        U256::from([
            0x3c208c16d87cfd47,
            0x97816a916871ca8d,
            0xb85045b68181585d,
            0x30644e72e131a029,
        ])
    }

    #[inline]
    #[allow(dead_code)]
    pub fn raw(&self) -> &U256 {
        unimplemented!("raw representation is not in Montgomery form")
    }

    pub fn set_bit(&mut self, bit: usize, to: bool) {
        self.0.set_bit(bit, to);
    }

    #[inline]
    #[cfg(not(target_os = "zkvm"))]
    pub(crate) fn cpu_add(mut self, other: Fq) -> Fq {
        self.0.add(&other.0, &Self::modulus());
        self
    }

    #[inline]
    #[cfg(not(target_os = "zkvm"))]
    pub(crate) fn cpu_sub(mut self, other: Fq) -> Fq {
        self.0.sub(&other.0, &Self::modulus());
        self
    }

    #[inline]
    #[cfg(not(target_os = "zkvm"))]
    pub(crate) fn cpu_mul(mut self, other: Fq) -> Fq {
        self.0.cpu_mul(&other.0, &Self::modulus());
        self
    }

    #[inline]
    #[cfg(not(target_os = "zkvm"))]
    pub(crate) fn cpu_neg(mut self) -> Fq {
        self.0.neg(&Self::modulus());
        self
    }

    #[cfg(not(target_os = "zkvm"))]
    pub(crate) fn cpu_inverse(self) -> Option<Fq> {
        if self.is_zero() {
            None
        } else {
            let mut inv = self;
            inv.0.invert(&Fq::modulus());
            Some(inv)
        }
    }

    #[inline]
    #[allow(dead_code)]
    pub(crate) fn add_inp(&mut self, other: &Fq) {
        #[cfg(target_os = "zkvm")]
        {
            let mut lhs = cast_mut::<Fq, [u64; 4]>(self);
            let rhs = cast_ref::<Fq, [u64; 4]>(&other);
            unsafe {
                pico_patch_libs::syscall_bn254_fp_addmod(lhs.as_mut_ptr(), rhs.as_ptr());
            }
        }
        #[cfg(not(target_os = "zkvm"))]
        {
            *self = self.cpu_add(*other);
        }
    }

    #[inline]
    #[allow(dead_code)]
    pub(crate) fn sub_inp(&mut self, other: &Fq) {
        #[cfg(target_os = "zkvm")]
        {
            let mut lhs = cast_mut::<Fq, [u64; 4]>(self);
            let rhs = cast_ref::<Fq, [u64; 4]>(&other);
            unsafe {
                pico_patch_libs::syscall_bn254_fp_submod(lhs.as_mut_ptr(), rhs.as_ptr());
            }
        }
        #[cfg(not(target_os = "zkvm"))]
        {
            *self = self.cpu_sub(*other);
        }
    }

    #[inline]
    #[allow(dead_code)]
    pub(crate) fn mul_inp(&mut self, other: &Fq) {
        #[cfg(target_os = "zkvm")]
        {
            let lhs = cast_mut::<Fq, [u64; 4]>(self);
            let rhs = cast_ref::<Fq, [u64; 4]>(&other);
            unsafe {
                pico_patch_libs::syscall_bn254_fp_mulmod(lhs.as_mut_ptr(), rhs.as_ptr());
            }
        }
        #[cfg(not(target_os = "zkvm"))]
        {
            *self = self.cpu_mul(*other);
        }
    }
}

impl FieldElement for Fq {
    #[inline]
    fn zero() -> Self {
        Fq(U256::from([0, 0, 0, 0]))
    }

    #[inline]
    fn one() -> Self {
        Fq(U256::from([1, 0, 0, 0]))
    }

    fn random<R: Rng>(rng: &mut R) -> Self {
        Fq(U256::random(rng, &Self::modulus()))
    }

    #[inline]
    fn is_zero(&self) -> bool {
        self.0.is_zero()
    }

    fn inverse(self) -> Option<Self> {
        if self.is_zero() {
            return None;
        }

        #[cfg(target_os = "zkvm")]
        {
            // The host computes the inverse; the block only builds the request.
            pico_patch_libs::unconstrained! {
                write(FD_FP_INV, &self.inverse_hook_request());
            }

            Some(self.inverse_from_hint(&read_vec()))
        }

        #[cfg(not(target_os = "zkvm"))]
        self.cpu_inverse()
    }
}

impl Add for Fq {
    type Output = Fq;

    #[inline]
    #[allow(unused_mut)]
    fn add(mut self, other: Fq) -> Fq {
        #[cfg(target_os = "zkvm")]
        {
            self.add_inp(&other);
            self
        }
        #[cfg(not(target_os = "zkvm"))]
        {
            self.cpu_add(other)
        }
    }
}

impl Sub for Fq {
    type Output = Fq;

    #[inline]
    #[allow(unused_mut)]
    fn sub(mut self, other: Fq) -> Fq {
        #[cfg(target_os = "zkvm")]
        {
            self.sub_inp(&other);
            self
        }
        #[cfg(not(target_os = "zkvm"))]
        {
            self.cpu_sub(other)
        }
    }
}

impl Mul for Fq {
    type Output = Fq;

    #[inline]
    fn mul(mut self, other: Fq) -> Fq {
        #[cfg(target_os = "zkvm")]
        {
            self.mul_inp(&other);
            self
        }
        #[cfg(not(target_os = "zkvm"))]
        {
            self.0.mul(&other.0, &Self::modulus());
            self
        }
    }
}

impl Div for Fq {
    type Output = Fq;

    #[inline]
    fn div(self, other: Fq) -> Fq {
        self * other.inverse().expect("division by zero")
    }
}

impl Neg for Fq {
    type Output = Fq;

    #[inline]
    #[allow(unused_mut)]
    fn neg(mut self) -> Fq {
        #[cfg(target_os = "zkvm")]
        {
            let mut out = Fq::zero();
            out.sub_inp(&self);
            out
        }
        #[cfg(not(target_os = "zkvm"))]
        {
            self.cpu_neg()
        }
    }
}

#[cfg(not(target_os = "zkvm"))]
lazy_static::lazy_static! {

    static ref FQ: U256 = U256::from([
        0x3c208c16d87cfd47,
        0x97816a916871ca8d,
        0xb85045b68181585d,
        0x30644e72e131a029
    ]);

    pub static ref FQ_MINUS3_DIV4: Fq =
        Fq::new(3.into()).expect("3 is a valid field element and static; qed").cpu_neg().cpu_mul(
        Fq::new(4.into()).expect("4 is a valid field element and static; qed").cpu_inverse()
            .expect("4 has inverse in Fq and is static; qed"));

    static ref FQ_MINUS1_DIV2: Fq =
        Fq::new(1.into()).expect("1 is a valid field element and static; qed").cpu_neg().cpu_mul(
        Fq::new(2.into()).expect("2 is a valid field element and static; qed").cpu_inverse()
            .expect("2 has inverse in Fq and is static; qed"));

}

impl Fq {
    #[cfg(not(target_os = "zkvm"))]
    pub(crate) fn cpu_pow<I: Into<U256>>(&self, by: I) -> Self {
        let mut res = Self::one();

        for i in by.into().bits() {
            res = res.cpu_mul(res);
            if i {
                res = res.cpu_mul(*self);
            }
        }

        res
    }

    /// The request for this element's inverse: the element, then the modulus.
    #[cfg(any(target_os = "zkvm", test))]
    fn inverse_hook_request(self) -> Vec<u8> {
        hook_request(&[self.0, Self::modulus()])
    }

    /// The inverse of this element, which is not zero, from the host's answer. The host is not
    /// trusted with it.
    #[cfg(any(target_os = "zkvm", test))]
    fn inverse_from_hint(self, answer: &[u8]) -> Self {
        let inv = Fq::new(hook_value(answer))
            .expect("the field-inverse hook answers with a canonical element");

        assert!(
            inv * self == Fq::one(),
            "Invalid hint supplied for Fq inverse"
        );

        inv
    }

    /// A non-square, which the square-root hook needs: for an element with no root it answers
    /// with a root of the element times this.
    #[cfg(any(target_os = "zkvm", test))]
    fn sqrt_nqr() -> Fq {
        Fq::new(3_u64.into()).unwrap()
    }

    /// The request for this element's square root: the element, the modulus, the non-square.
    #[cfg(any(target_os = "zkvm", test))]
    fn sqrt_hook_request(&self) -> Vec<u8> {
        hook_request(&[self.0, Self::modulus(), Self::sqrt_nqr().0])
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
        let root = Fq::new(hook_value(answer))
            .expect("the square-root hook answers with a canonical element");

        match status[0] {
            1 => {
                assert!(
                    root * root == *self,
                    "Invalid hint supplied for Fq sqrt: not a square root"
                );

                Some(root)
            }
            0 => {
                // A root that shows a non-square is never zero.
                assert!(
                    !root.is_zero(),
                    "Invalid hint supplied for Fq sqrt: zero shows nothing"
                );
                assert!(
                    root * root == Self::sqrt_nqr() * *self,
                    "Invalid hint supplied for Fq sqrt: no proof that the element is not a square"
                );

                None
            }
            _ => panic!("Invalid hint supplied for Fq sqrt: the status is neither 0 nor 1"),
        }
    }

    pub fn sqrt(&self) -> Option<Self> {
        #[cfg(not(target_os = "zkvm"))]
        fn cpu_sqrt(f: &Fq) -> Option<Fq> {
            let a1 = f.cpu_pow(*FQ_MINUS3_DIV4);
            let a1a = a1.cpu_mul(*f);
            let a0 = a1.cpu_mul(a1a);
            let mut am1 = *FQ;
            am1.sub(&1.into(), &FQ);
            if a0 == Fq::new(am1).unwrap() {
                None
            } else {
                Some(a1a)
            }
        }

        #[cfg(target_os = "zkvm")]
        {
            if self.is_zero() {
                return Some(Self::zero());
            }

            // The host computes the root; the block only builds the request.
            pico_patch_libs::unconstrained! {
                write(FD_FP_SQRT, &self.sqrt_hook_request());
            }

            // The hook answers with a status, then a root.
            let status = read_vec();
            let root = read_vec();

            self.sqrt_from_hint(&status, &root)
        }

        #[cfg(not(target_os = "zkvm"))]
        cpu_sqrt(self)
    }
}

impl Sqrt for Fq {
    fn sqrt(&self) -> Option<Self> {
        self.sqrt()
    }
}

#[inline]
pub fn const_fq(i: [u64; 4]) -> Fq {
    Fq::new(U256::from(i)).unwrap()
}

#[test]
fn test_rsquared() {
    let rng = &mut ::rand::thread_rng();

    for _ in 0..1000 {
        let a = Fr::random(rng);
        let b: U256 = a.into();
        let c = Fr::new(b).unwrap();

        assert_eq!(a, c);
    }

    for _ in 0..1000 {
        let a = Fq::random(rng);
        let b: U256 = a.into();
        let c = Fq::new(b).unwrap();

        assert_eq!(a, c);
    }
}

#[test]
fn sqrt_fq() {
    // from zcash test_proof.cpp
    let fq1 = Fq::from_str(
        "5204065062716160319596273903996315000119019512886596366359652578430118331601",
    )
    .unwrap();
    let fq2 = Fq::from_str("348579348568").unwrap();

    assert_eq!(fq1, fq2.sqrt().expect("348579348568 is quadratic residue"));
}

/// A value as a field hook answers with it.
#[cfg(test)]
fn be(x: U256) -> [u8; 32] {
    let mut bytes = [0u8; 32];
    x.to_big_endian(&mut bytes).unwrap();
    bytes
}

#[cfg(test)]
const Q_BYTES: [u8; 32] = [
    0x30, 0x64, 0x4e, 0x72, 0xe1, 0x31, 0xa0, 0x29, 0xb8, 0x50, 0x45, 0xb6, 0x81, 0x81, 0x58, 0x5d,
    0x97, 0x81, 0x6a, 0x91, 0x68, 0x71, 0xca, 0x8d, 0x3c, 0x20, 0x8c, 0x16, 0xd8, 0x7c, 0xfd, 0x47,
];

#[test]
fn test_hook_requests() {
    let x = Fq::new(0x0102_0304u64.into()).unwrap();
    let request = x.inverse_hook_request();

    assert_eq!(request.len(), 4 + 2 * 32);
    assert_eq!(request[..4], [0, 0, 0, 32]);
    assert_eq!(request[4..32], [0; 28]);
    assert_eq!(request[32..36], [1, 2, 3, 4]);
    assert_eq!(request[36..], Q_BYTES);
    assert_eq!(hook_value(&request[4..36]), x.0);

    // The same, then the non-square 3.
    let sqrt_request = x.sqrt_hook_request();

    assert_eq!(sqrt_request.len(), 4 + 3 * 32);
    assert_eq!(sqrt_request[..68], request);
    assert_eq!(sqrt_request[68..99], [0; 31]);
    assert_eq!(sqrt_request[99], 3);

    // r differs from q in its low half.
    let request = Fr::new(0x0102_0304u64.into())
        .unwrap()
        .inverse_hook_request();

    assert_eq!(request[..36], x.inverse_hook_request()[..36]);
    assert_eq!(request[36..52], Q_BYTES[..16]);
    assert_eq!(request[36..], be(Fr::modulus()));
    assert_ne!(request[52..], Q_BYTES[16..]);
}

#[test]
#[should_panic(expected = "a field hook answers with 32-byte values")]
fn test_hook_value_of_the_wrong_length() {
    hook_value(&[0; 31]);
}

#[test]
fn test_inverse_from_hint() {
    for x in ["1", "3", "348579348568"] {
        let a = Fq::from_str(x).unwrap();
        let inv = a.inverse().unwrap();
        assert_eq!(a.inverse_from_hint(&be(inv.0)), inv);

        let a = Fr::from_str(x).unwrap();
        let inv = a.inverse().unwrap();
        assert_eq!(a.inverse_from_hint(&be(inv.0)), inv);
    }
}

#[test]
#[should_panic(expected = "Invalid hint supplied for Fq inverse")]
fn test_fq_inverse_from_wrong_hint() {
    let a = Fq::from_str("3").unwrap();

    a.inverse_from_hint(&be(a.0));
}

#[test]
#[should_panic(expected = "Invalid hint supplied for Fr inverse")]
fn test_fr_inverse_from_wrong_hint() {
    let a = Fr::from_str("3").unwrap();

    a.inverse_from_hint(&be(a.0));
}

#[test]
#[should_panic(expected = "the field-inverse hook answers with a canonical element")]
fn test_inverse_from_non_canonical_hint() {
    Fq::one().inverse_from_hint(&Q_BYTES);
}

/// The big-endian bytes of `modulus + 1`, which is one and is not canonical.
#[cfg(test)]
fn one_plus(modulus: U256) -> [u8; 32] {
    let mut bytes = be(modulus);
    assert!(bytes[31] < 255);
    bytes[31] += 1;
    bytes
}

// One is its own inverse and its own root. `modulus + 1` is neither: an answer is canonical.

#[test]
#[should_panic(expected = "the field-inverse hook answers with a canonical element")]
fn test_fq_inverse_from_hint_that_is_right_modulo_q() {
    Fq::one().inverse_from_hint(&one_plus(Fq::modulus()));
}

#[test]
#[should_panic(expected = "the field-inverse hook answers with a canonical element")]
fn test_fr_inverse_from_hint_that_is_right_modulo_r() {
    Fr::one().inverse_from_hint(&one_plus(Fr::modulus()));
}

#[test]
#[should_panic(expected = "the square-root hook answers with a canonical element")]
fn test_sqrt_from_hint_that_is_right_modulo_q() {
    Fq::one().sqrt_from_hint(&[1], &one_plus(Fq::modulus()));
}

#[test]
#[should_panic(expected = "the square-root hook answers with a canonical element")]
fn test_sqrt_from_non_canonical_proof_of_a_non_square() {
    // 3 is a root of 3 * 3, and so would q + 3 be.
    let mut answer = one_plus(Fq::modulus());
    answer[31] += 2;

    Fq::sqrt_nqr().sqrt_from_hint(&[0], &answer);
}

/// The host's hook gives `x^((q + 1) / 4)` for a square `x`, which is the root this crate
/// computes in software, so `sqrt` returns the same value on either path.
#[test]
fn test_sqrt_gives_the_root_the_hook_gives() {
    let five = Fq::from_str("5").unwrap();

    assert_eq!((five * five).sqrt().unwrap(), -five);
    assert_eq!(Fq::one().sqrt().unwrap(), Fq::one());
}

#[test]
fn test_sqrt_from_hint() {
    let five = Fq::from_str("5").unwrap();
    let square = five * five;

    assert_eq!(square.sqrt_from_hint(&[1], &be(five.0)), Some(five));
    assert_eq!(square.sqrt_from_hint(&[1], &be((-five).0)), Some(-five));

    // 3 is not a square, and 3 is a root of 3 * 3.
    let three = Fq::sqrt_nqr();

    assert_eq!(three.sqrt(), None);
    assert_eq!(three.sqrt_from_hint(&[0], &be(three.0)), None);
}

#[test]
#[should_panic(expected = "Invalid hint supplied for Fq sqrt: not a square root")]
fn test_sqrt_from_wrong_hint() {
    let five = Fq::from_str("5").unwrap();

    (five * five).sqrt_from_hint(&[1], &be(Fq::one().0));
}

/// 3 is a root of 3 * 3, not of 3.
#[test]
#[should_panic(expected = "Invalid hint supplied for Fq sqrt: not a square root")]
fn test_sqrt_from_hint_that_calls_a_non_square_a_square() {
    let three = Fq::sqrt_nqr();

    three.sqrt_from_hint(&[1], &be(three.0));
}

#[test]
#[should_panic(expected = "no proof that the element is not a square")]
fn test_sqrt_from_hint_that_calls_a_square_a_non_square() {
    let five = Fq::from_str("5").unwrap();

    (five * five).sqrt_from_hint(&[0], &be(five.0));
}

#[test]
#[should_panic(expected = "Invalid hint supplied for Fq sqrt: zero shows nothing")]
fn test_sqrt_from_zero_hint_that_calls_a_square_a_non_square() {
    let five = Fq::from_str("5").unwrap();

    (five * five).sqrt_from_hint(&[0], &be(Fq::zero().0));
}

/// Zero is a root of zero times anything.
#[test]
#[should_panic(expected = "Invalid hint supplied for Fq sqrt: zero shows nothing")]
fn test_sqrt_from_hint_that_calls_zero_a_non_square() {
    Fq::zero().sqrt_from_hint(&[0], &be(Fq::zero().0));
}

// A true root with a status that is not one byte.

#[test]
#[should_panic(expected = "the square-root hook answers with a status of one byte")]
fn test_sqrt_from_hint_without_status() {
    let five = Fq::from_str("5").unwrap();

    (five * five).sqrt_from_hint(&[], &be(five.0));
}

#[test]
#[should_panic(expected = "the square-root hook answers with a status of one byte")]
fn test_sqrt_from_hint_with_two_status_bytes() {
    let five = Fq::from_str("5").unwrap();

    (five * five).sqrt_from_hint(&[1, 1], &be(five.0));
}

// A true root with a status that is neither 0 nor 1.

#[test]
#[should_panic(expected = "Invalid hint supplied for Fq sqrt: the status is neither 0 nor 1")]
fn test_sqrt_from_hint_with_status_2() {
    let five = Fq::from_str("5").unwrap();

    (five * five).sqrt_from_hint(&[2], &be(five.0));
}

#[test]
#[should_panic(expected = "Invalid hint supplied for Fq sqrt: the status is neither 0 nor 1")]
fn test_sqrt_from_hint_with_status_255() {
    let five = Fq::from_str("5").unwrap();

    (five * five).sqrt_from_hint(&[255], &be(five.0));
}
