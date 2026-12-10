use crate::arith::U256;
use crate::fields::{const_fq, FieldElement, Fq, Fq2, Fq6};
#[cfg(any(target_os = "zkvm", test))]
use core::convert::TryInto;
use core::ops::{Add, Div, Mul, Neg, Sub};
use rand::Rng;

#[cfg(target_os = "zkvm")]
use pico_patch_libs::{
    io::{read_vec, write, FD_BN254_FINAL_EXP},
    unconstrained,
};

/// The bytes of a coefficient in `Fq`, and of an element: twelve of them.
#[cfg(any(target_os = "zkvm", test))]
const FQ_BYTES: usize = 32;
#[cfg(any(target_os = "zkvm", test))]
const FQ12_BYTES: usize = 12 * FQ_BYTES;

fn frobenius_coeffs_c1(power: usize) -> Fq2 {
    match power % 12 {
        0 => Fq2::one(),
        1 => Fq2::new(
            const_fq([
                0xd60b35dadcc9e470,
                0x5c521e08292f2176,
                0xe8b99fdd76e68b60,
                0x1284b71c2865a7df,
            ]),
            const_fq([
                0xca5cf05f80f362ac,
                0x747992778eeec7e5,
                0xa6327cfe12150b8e,
                0x246996f3b4fae7e6,
            ]),
        ),
        2 => Fq2::new(
            const_fq([
                0xe4bd44e5607cfd49,
                0xc28f069fbb966e3d,
                0x5e6dd9e7e0acccb0,
                0x30644e72e131a029,
            ]),
            Fq::zero(),
        ),
        3 => Fq2::new(
            const_fq([
                0xe86f7d391ed4a67f,
                0x894cb38dbe55d24a,
                0xefe9608cd0acaa90,
                0x19dc81cfcc82e4bb,
            ]),
            const_fq([
                0x7694aa2bf4c0c101,
                0x7f03a5e397d439ec,
                0x6cbeee33576139d,
                0xabf8b60be77d73,
            ]),
        ),
        _ => unimplemented!(),
    }
}

/// A 27th root of unity `w` to the power `i`, for `i` up to 2. `w` is a multiple of `v` and its
/// square a multiple of `v^2`, so each is one coefficient in `Fq2`.
#[cfg(any(target_os = "zkvm", test))]
pub(crate) fn root_of_unity_27(i: u8) -> Fq12 {
    let coefficient = |c0: [u64; 4], c1: [u64; 4]| Fq2::new(const_fq(c0), const_fq(c1));
    let c0 = match i {
        0 => return Fq12::one(),
        1 => Fq6::new(
            Fq2::zero(),
            coefficient(
                [
                    0xbf9094793132b563,
                    0x992478d2aeef5cde,
                    0x862867ef12a24eb7,
                    0x14f790bbd583653f,
                ],
                [
                    0x4c0093fe44aacc65,
                    0x44c8873b8927d16d,
                    0x4f84e31d49aece1f,
                    0x0a063e5502b196f6,
                ],
            ),
            Fq2::zero(),
        ),
        2 => Fq6::new(
            Fq2::zero(),
            Fq2::zero(),
            coefficient(
                [
                    0xb5e6b6dfd4321dca,
                    0x3f3cb8c1dd39b80b,
                    0xc1eb3bbd9c1e9b42,
                    0x2c2ccde2939a2395,
                ],
                [
                    0x96717708b26d629e,
                    0x9a3e9479e94ee8aa,
                    0xa7a491142fe71614,
                    0x02ddc55f797fde92,
                ],
            ),
        ),
        _ => unimplemented!(),
    };
    Fq12::new(c0, Fq6::zero())
}

#[derive(Copy, Clone, Debug, PartialEq, Eq)]
#[repr(C)]
pub struct Fq12 {
    c0: Fq6,
    c1: Fq6,
}

impl Fq12 {
    pub fn new(c0: Fq6, c1: Fq6) -> Self {
        Fq12 { c0, c1 }
    }

    fn final_exponentiation_first_chunk(&self) -> Option<Fq12> {
        match self.inverse() {
            Some(b) => {
                let a = self.unitary_inverse();
                let c = a * b;
                let d = c.frobenius_map(2);

                Some(d * c)
            }
            None => None,
        }
    }

    fn final_exponentiation_last_chunk(&self) -> Fq12 {
        let a = self.exp_by_neg_z();
        let b = a.cyclotomic_squared();
        let c = b.cyclotomic_squared();
        let d = c * b;

        let e = d.exp_by_neg_z();
        let f = e.cyclotomic_squared();
        let g = f.exp_by_neg_z();
        let h = d.unitary_inverse();
        let i = g.unitary_inverse();

        let j = i * e;
        let k = j * h;
        let l = k * b;
        let m = k * e;
        let n = *self * m;

        let o = l.frobenius_map(1);
        let p = o * n;

        let q = k.frobenius_map(2);
        let r = q * p;

        let s = self.unitary_inverse();
        let t = s * l;
        let u = t.frobenius_map(3);

        u * r
    }

    pub fn final_exponentiation(&self) -> Option<Fq12> {
        self.final_exponentiation_first_chunk()
            .map(|a| a.final_exponentiation_last_chunk())
    }

    /// Whether the final exponentiation of `self`, the output of a Miller loop, is 1.
    ///
    /// In the zkVM the host is asked for a witness of that first, and its answer is taken as
    /// `final_exponentiation_is_one_given` says. Elsewhere the final exponentiation is computed.
    pub fn final_exponentiation_is_one(&self) -> bool {
        #[cfg(target_os = "zkvm")]
        {
            // The host finds the witness; the block only builds the request.
            unconstrained! {
                write(FD_BN254_FINAL_EXP, &self.to_bytes());
            }
            self.final_exponentiation_is_one_given(&read_vec())
        }

        #[cfg(not(target_os = "zkvm"))]
        {
            self.computed_final_exponentiation_is_one()
        }
    }

    /// What the zkVM concludes from the host's `answer` about `self`. The witness is the
    /// prover's to choose: one that fails its check panics, and one that holds settles the
    /// question. When the host has none, the final exponentiation is computed. An answer that is
    /// neither panics.
    #[cfg(any(target_os = "zkvm", test))]
    pub(crate) fn final_exponentiation_is_one_given(&self, answer: &[u8]) -> bool {
        let witness = Self::residue_witness_in(answer)
            .expect("the host's answer about the final exponentiation is malformed");
        match witness {
            Some((c, i)) => {
                assert!(
                    self.has_residue_witness(&c, i),
                    "the host's witness of the final exponentiation fails its check"
                );
                true
            }
            None => self.computed_final_exponentiation_is_one(),
        }
    }

    /// Whether [`Self::final_exponentiation`] of `self` is 1. It raises to a power of `h` that
    /// gives the same answer as `h`: see `has_residue_witness`.
    fn computed_final_exponentiation_is_one(&self) -> bool {
        self.final_exponentiation()
            .expect("miller loop cannot produce zero")
            == Fq12::one()
    }

    /// The twelve coefficients in `Fq`, big-endian in 32 bytes each: those of `c0` before those
    /// of `c1`, and in each the three coefficients in `Fq2` in order, real part first.
    #[cfg(any(target_os = "zkvm", test))]
    pub(crate) fn to_bytes(self) -> [u8; FQ12_BYTES] {
        let mut bytes = [0; FQ12_BYTES];
        let coefficients = [
            self.c0.c0, self.c0.c1, self.c0.c2, self.c1.c0, self.c1.c1, self.c1.c2,
        ];
        let pairs = bytes.chunks_exact_mut(2 * FQ_BYTES);
        for (pair, coefficient) in pairs.zip(coefficients.iter()) {
            let (real, imaginary) = pair.split_at_mut(FQ_BYTES);
            U256::from(*coefficient.real()).to_big_endian(real).unwrap();
            U256::from(*coefficient.imaginary())
                .to_big_endian(imaginary)
                .unwrap();
        }
        bytes
    }

    /// The element these bytes hold, in the layout of [`Self::to_bytes`], if every coefficient
    /// is below the modulus.
    #[cfg(any(target_os = "zkvm", test))]
    pub(crate) fn from_bytes(bytes: &[u8; FQ12_BYTES]) -> Option<Self> {
        let mut coefficients = [Fq::zero(); 12];
        for (coefficient, chunk) in coefficients.iter_mut().zip(bytes.chunks_exact(FQ_BYTES)) {
            *coefficient = Fq::new(U256::from_slice(chunk).ok()?)?;
        }
        let c = |i: usize| Fq2::new(coefficients[2 * i], coefficients[2 * i + 1]);
        Some(Fq12::new(
            Fq6::new(c(0), c(1), c(2)),
            Fq6::new(c(3), c(4), c(5)),
        ))
    }

    /// The host's answer about a final exponentiation: `Ok(None)` for the one byte 0, which says
    /// it has no witness; `Ok(Some((c, i)))` for the byte 1, then `i`, at most 2, then `c`; and
    /// `Err` for anything else.
    #[cfg(any(target_os = "zkvm", test))]
    pub(crate) fn residue_witness_in(answer: &[u8]) -> Result<Option<(Fq12, u8)>, ()> {
        match answer {
            [0] => Ok(None),
            [1, i @ 0..=2, c @ ..] => {
                let c = c.try_into().ok().and_then(Self::from_bytes).ok_or(())?;
                Ok(Some((c, *i)))
            }
            _ => Err(()),
        }
    }

    /// `self^(6x + 2)`, for the parameter `x` of the curve.
    #[cfg(any(target_os = "zkvm", test))]
    pub(crate) fn pow_six_x_plus_two(&self) -> Fq12 {
        // 6x + 2 = 2^64 + LOW.
        const LOW: u64 = 0x9d797039be763ba8;

        let mut res = *self;
        for i in (0..u64::BITS).rev() {
            res = res.squared();
            if (LOW >> i) & 1 == 1 {
                res = res * *self;
            }
        }
        res
    }

    /// Whether `c` and `i` witness that the final exponentiation of `self` is 1:
    ///
    /// ```text
    /// c != 0,  i <= 2,  self * w^i = c^lambda
    /// ```
    ///
    /// for `lambda = 6x + 2 + q - q^2 + q^3` and `w` a 27th root of unity.
    ///
    /// The question is whether `self^h = 1` for `h = (q^12 - 1) / r`. `lambda` is a multiple of
    /// `r`, so `c^lambda` raised to `h` is `c` raised to a multiple of `q^12 - 1`, which is 1
    /// unless `c` is 0; and 27 divides `h`, so `w^h = 1`. Hence `self^h = 1`. The other way,
    /// whenever `self^h = 1` such a `c` and `i` exist. The tests compute the integers.
    ///
    /// [`Self::final_exponentiation`] raises to `k * h` with `k = 2x(6x^2 + 3x + 1)`, not to `h`.
    /// `self^h` is 1 or of order `r`, and `k` is prime to `r`, so `self^(k * h) = 1` exactly when
    /// `self^h = 1`: both answer the same question.
    #[cfg(any(target_os = "zkvm", test))]
    pub(crate) fn has_residue_witness(&self, c: &Fq12, i: u8) -> bool {
        if c.is_zero() || i > 2 {
            return false;
        }
        // The power of `q^2`, which `lambda` subtracts, goes to the other side.
        let scaled = if i == 0 {
            *self
        } else {
            *self * root_of_unity_27(i)
        };
        scaled * c.frobenius_map(2)
            == c.pow_six_x_plus_two() * c.frobenius_map(1) * c.frobenius_map(3)
    }

    pub fn frobenius_map(&self, power: usize) -> Self {
        Fq12 {
            c0: self.c0.frobenius_map(power),
            c1: self
                .c1
                .frobenius_map(power)
                .scale(frobenius_coeffs_c1(power)),
        }
    }

    pub fn exp_by_neg_z(&self) -> Fq12 {
        self.cyclotomic_pow(U256::from([4965661367192848881, 0, 0, 0]))
            .unitary_inverse()
    }

    pub fn unitary_inverse(&self) -> Fq12 {
        Fq12::new(self.c0, -self.c1)
    }

    pub fn mul_by_024(&self, ell_0: Fq2, ell_vw: Fq2, ell_vv: Fq2) -> Fq12 {
        let mut z0 = self.c0.c0;
        let mut z1 = self.c0.c1;
        let mut z2 = self.c0.c2;
        let mut z3 = self.c1.c0;
        let mut z4 = self.c1.c1;
        let mut z5 = self.c1.c2;
        let x0 = ell_0;
        let x2 = ell_vv;
        let x4 = ell_vw;

        let mut d0 = z0;
        d0.mul_inp(&x0);
        let mut d2 = z2;
        d2.mul_inp(&x2);
        let mut d4 = z4;
        d4.mul_inp(&x4);

        let mut t2 = z0;
        t2.add_inp(&z4);
        let mut t1 = z0;
        t1.add_inp(&z2);
        let mut s0 = z1;
        s0.add_inp(&z3);
        s0.add_inp(&z5);

        let mut s1 = z1;
        s1.mul_inp(&x2);
        let mut t3 = s1;
        t3.add_inp(&d4);
        let mut t4 = t3;
        t4.mul_by_nonresidue_inp();
        t4.add_inp(&d0);
        z0 = t4;

        let mut t3 = z5;
        t3.mul_inp(&x4);
        s1.add_inp(&t3);
        t3.add_inp(&d2);
        t4 = t3;
        t4.mul_by_nonresidue_inp();
        t3 = z1;
        t3.mul_inp(&x0);
        s1.add_inp(&t3);
        t4.add_inp(&t3);
        z1 = t4;

        let mut t0 = x0;
        t0.add_inp(&x2);
        t3 = t1;
        t3.mul_inp(&t0);
        t3.sub_inp(&d0);
        t3.sub_inp(&d2);
        t4 = z3;
        t4.mul_inp(&x4);
        s1.add_inp(&t4);
        t3.add_inp(&t4);
        t0 = z2;
        t0.add_inp(&z4);
        z2 = t3;

        let mut t1 = x2;
        t1.add_inp(&x4);
        t3 = t0;
        t3.mul_inp(&t1);
        t3.sub_inp(&d2);
        t3.sub_inp(&d4);
        t4 = t3;
        t4.mul_by_nonresidue_inp();
        t3 = z3;
        t3.mul_inp(&x0);
        s1.add_inp(&t3);
        t4.add_inp(&t3);
        z3 = t4;

        t3 = z5;
        t3.mul_inp(&x2);
        s1.add_inp(&t3);
        t4 = t3;
        t4.mul_by_nonresidue_inp();
        t0 = x0;
        t0.add_inp(&x4);
        t3 = t2;
        t3.mul_inp(&t0);
        t3.sub_inp(&d0);
        t3.sub_inp(&d4);
        t4.add_inp(&t3);
        z4 = t4;

        t0 = x0;
        t0.add_inp(&x2);
        t0.add_inp(&x4);
        t3 = s0;
        t3.mul_inp(&t0);
        t3.sub_inp(&s1);
        z5 = t3;

        Fq12 {
            c0: Fq6::new(z0, z1, z2),
            c1: Fq6::new(z3, z4, z5),
        }
    }

    pub fn cyclotomic_squared(&self) -> Self {
        let z0 = self.c0.c0;
        let z4 = self.c0.c1;
        let z3 = self.c0.c2;
        let z2 = self.c1.c0;
        let z1 = self.c1.c1;
        let z5 = self.c1.c2;

        let mut tmp = z0;
        tmp.mul_inp(&z1);
        let mut t0 = z0;
        t0.add_inp(&z1);
        let mut t1 = z1;
        t1.mul_by_nonresidue_inp();
        t1.add_inp(&z0);
        t0.mul_inp(&t1);
        t0.sub_inp(&tmp);
        t0.sub_inp(&tmp.mul_by_nonresidue());
        let mut t1 = tmp;
        t1.double_inp();

        let mut tmp = z2;
        tmp.mul_inp(&z3);
        let mut t2 = z2;
        t2.add_inp(&z3);
        let mut t3 = z3;
        t3.mul_by_nonresidue_inp();
        t3.add_inp(&z2);
        t2.mul_inp(&t3);
        t2.sub_inp(&tmp);
        t2.sub_inp(&tmp.mul_by_nonresidue());
        let mut t3 = tmp;
        t3.double_inp();

        let mut tmp = z4;
        tmp.mul_inp(&z5);
        let mut t4 = z4;
        t4.add_inp(&z5);
        let mut t5 = z5;
        t5.mul_by_nonresidue_inp();
        t5.add_inp(&z4);
        t4.mul_inp(&t5);
        t4.sub_inp(&tmp);
        t4.sub_inp(&tmp.mul_by_nonresidue());
        let mut t5 = tmp;
        t5.double_inp();

        let mut new_z0 = t0;
        new_z0.sub_inp(&z0);
        new_z0.double_inp();
        new_z0.add_inp(&t0);

        let mut new_z1 = t1;
        new_z1.add_inp(&z1);
        new_z1.double_inp();
        new_z1.add_inp(&t1);

        let mut new_z2 = t5;
        new_z2.mul_by_nonresidue_inp();
        new_z2.add_inp(&z2);
        new_z2.double_inp();
        new_z2.add_inp(&t5.mul_by_nonresidue());

        let mut new_z3 = t4;
        new_z3.sub_inp(&z3);
        new_z3.double_inp();
        new_z3.add_inp(&t4);

        let mut new_z4 = t2;
        new_z4.sub_inp(&z4);
        new_z4.double_inp();
        new_z4.add_inp(&t2);

        let mut new_z5 = t3;
        new_z5.add_inp(&z5);
        new_z5.double_inp();
        new_z5.add_inp(&t3);

        Fq12 {
            c0: Fq6::new(new_z0, new_z4, new_z3),
            c1: Fq6::new(new_z2, new_z1, new_z5),
        }
    }

    pub fn cyclotomic_pow<I: Into<U256>>(&self, by: I) -> Self {
        let mut res = Self::one();

        let mut found_one = false;

        for i in by.into().bits() {
            if found_one {
                res = res.cyclotomic_squared();
            }

            if i {
                found_one = true;
                res = *self * res;
            }
        }

        res
    }
}

impl FieldElement for Fq12 {
    fn zero() -> Self {
        Fq12 {
            c0: Fq6::zero(),
            c1: Fq6::zero(),
        }
    }

    fn one() -> Self {
        Fq12 {
            c0: Fq6::one(),
            c1: Fq6::zero(),
        }
    }

    fn random<R: Rng>(rng: &mut R) -> Self {
        Fq12 {
            c0: Fq6::random(rng),
            c1: Fq6::random(rng),
        }
    }

    fn is_zero(&self) -> bool {
        self.c0.is_zero() && self.c1.is_zero()
    }

    fn squared(&self) -> Self {
        let mut ab = self.c0;
        ab.mul_inp(&self.c1);

        // c0' = (c1*β + c0) * (c0 + c1) - ab - ab*β
        let mut t0 = self.c1;
        t0.mul_by_nonresidue_inp();
        t0.add_inp(&self.c0);
        let mut t1 = self.c0;
        t1.add_inp(&self.c1);
        t0.mul_inp(&t1);
        t0.sub_inp(&ab);
        let mut ab_nr = ab;
        ab_nr.mul_by_nonresidue_inp();
        t0.sub_inp(&ab_nr);

        // c1' = 2*ab
        ab.double_inp();

        Fq12 { c0: t0, c1: ab }
    }

    fn inverse(self) -> Option<Self> {
        let mut t = self.c1.squared();
        t.mul_by_nonresidue_inp();
        let mut discriminant = self.c0.squared();
        discriminant.sub_inp(&t);

        discriminant.inverse().map(|inv| {
            let mut new_c0 = inv;
            new_c0.mul_inp(&self.c0);
            let mut new_c1 = inv;
            new_c1.mul_inp(&self.c1);
            new_c1.neg_inp();
            Fq12 {
                c0: new_c0,
                c1: new_c1,
            }
        })
    }
}

impl Mul for Fq12 {
    type Output = Fq12;

    fn mul(self, other: Fq12) -> Fq12 {
        let mut aa = self.c0;
        aa.mul_inp(&other.c0);
        let mut bb = self.c1;
        bb.mul_inp(&other.c1);

        // c0' = bb*β + aa
        let mut new_c0 = bb;
        new_c0.mul_by_nonresidue_inp();
        new_c0.add_inp(&aa);

        // c1' = (c0+c1)*(o.c0+o.c1) - aa - bb
        let mut sum_self = self.c0;
        sum_self.add_inp(&self.c1);
        let mut sum_other = other.c0;
        sum_other.add_inp(&other.c1);
        sum_self.mul_inp(&sum_other);
        sum_self.sub_inp(&aa);
        sum_self.sub_inp(&bb);

        Fq12 {
            c0: new_c0,
            c1: sum_self,
        }
    }
}

impl Div for Fq12 {
    type Output = Fq12;

    fn div(self, other: Fq12) -> Fq12 {
        self * other.inverse().expect("division by zero")
    }
}

impl Sub for Fq12 {
    type Output = Fq12;

    fn sub(self, other: Fq12) -> Fq12 {
        let mut result = self;
        result.c0.sub_inp(&other.c0);
        result.c1.sub_inp(&other.c1);
        result
    }
}

impl Add for Fq12 {
    type Output = Fq12;

    fn add(self, other: Fq12) -> Fq12 {
        let mut result = self;
        result.c0.add_inp(&other.c0);
        result.c1.add_inp(&other.c1);
        result
    }
}

impl Neg for Fq12 {
    type Output = Fq12;

    fn neg(self) -> Fq12 {
        let mut result = self;
        result.c0.neg_inp();
        result.c1.neg_inp();
        result
    }
}
