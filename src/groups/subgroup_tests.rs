//! The test of membership in G2 against the definition, on points of the group and on points of
//! the curve outside it, and the integers the test's comment relies on.

use super::{AffineG2, Error, G2Params, GroupElement, GroupParams, BN_X, G2};
use crate::arith::U256;
use crate::fields::{FieldElement, Fq, Fq2, Fr};
use alloc::string::ToString;
use num_bigint::{BigInt, BigUint, Sign};
use rand::{rngs::StdRng, Rng, SeedableRng};

/// `[r]P = O`, the definition, as this crate tested it before.
fn killed_by_r(p: &G2) -> bool {
    (*p * (-Fr::one())) + *p == G2::zero()
}

/// `[k]P` for any `k`: `Mul<Fr>` reduces its scalar by `r`.
fn mul(p: &G2, k: &BigInt) -> G2 {
    let mut acc = G2::zero();
    for i in (0..k.bits()).rev() {
        acc = acc.double();
        if k.magnitude().bit(i) {
            acc += *p;
        }
    }
    if k.sign() == Sign::Minus {
        -acc
    } else {
        acc
    }
}

fn x() -> BigInt {
    BigInt::from(BN_X)
}

/// The modulus of the field.
fn q() -> BigInt {
    let x = x();
    36 * x.pow(4) + 36 * x.pow(3) + 24 * x.pow(2) + 6 * &x + 1
}

/// The order of the group.
fn r() -> BigInt {
    let x = x();
    36 * x.pow(4) + 36 * x.pow(3) + 18 * x.pow(2) + 6 * &x + 1
}

/// The trace of the Frobenius.
fn t() -> BigInt {
    6 * x().pow(2) + 1
}

/// The cofactor: the curve has `h * r` points over `Fq2`.
fn h() -> BigInt {
    q() - 1 + t()
}

/// The prime factors of `h` below 2^64.
const SMALL_ORDERS: [u64; 3] = [10069, 5864401, 1875725156269];

/// The fourth and last prime factor of `h`, of 178 bits.
fn large_order() -> BigInt {
    "197620364512881247228717050342013327560683201906968909"
        .parse()
        .unwrap()
}

/// The four prime factors of `h`. With `r` they are the primes a point's order is made of.
fn cofactor_primes() -> [BigInt; 4] {
    let [a, b, c] = SMALL_ORDERS.map(BigInt::from);
    [a, b, c, large_order()]
}

fn gcd(mut a: BigUint, mut b: BigUint) -> BigUint {
    while b != BigUint::from(0u8) {
        let rest = &a % &b;
        a = b;
        b = rest;
    }
    a
}

fn fq2(c0: &str, c1: &str) -> Fq2 {
    Fq2::new(Fq::from_str(c0).unwrap(), Fq::from_str(c1).unwrap())
}

fn on_curve(p: &G2) -> bool {
    let p = p.to_affine().unwrap();
    p.y().squared() == p.x().squared() * *p.x() + G2Params::coeff_b()
}

/// A point of the curve over `Fq2`: almost never one of the group, which is one point in `h`.
fn curve_point<R: Rng>(rng: &mut R) -> G2 {
    loop {
        let x = Fq2::random(rng);
        if let Some(y) = (x.squared() * x + G2Params::coeff_b()).sqrt() {
            return G2::new(x, y, Fq2::one());
        }
    }
}

fn group_point<R: Rng>(rng: &mut R) -> G2 {
    G2::one() * Fr::random(rng)
}

/// A point of the given prime order, a factor of `h`.
fn point_of_order<R: Rng>(rng: &mut R, order: &BigInt) -> G2 {
    loop {
        let p = mul(&curve_point(rng), &(h() * r() / order));
        if !p.is_zero() {
            assert!(mul(&p, order).is_zero());
            return p;
        }
    }
}

/// Points of the curve outside the group, from an implementation that shares no code with this
/// crate: one of each prime order `h` has, and one of order `h * r`.
fn points_from_elsewhere() -> [(Option<BigInt>, G2); 5] {
    let point = |x0, x1, y0, y1| G2::new(fq2(x0, x1), fq2(y0, y1), Fq2::one());
    [
        (
            Some(BigInt::from(10069u64)),
            point(
                "4242634849718820627804129782679212846596216250800357153573377659391452783136",
                "4090691240069120759315065246361479212225481603880806462190371469740321855829",
                "4036134539015862464601354023457425837374351772731204885288899915281815968009",
                "14246355983925667385542481804049836001858086658182638075692928252062425245302",
            ),
        ),
        (
            Some(BigInt::from(5864401u64)),
            point(
                "20525178450060709551485105910910568386908746052614997316610714770322456752691",
                "8349188462385473271851183370399211320990557402257776390542997640146865097396",
                "19123853049010149751177720435523736305565120933827721296949328145385353607997",
                "7518493020955501002415962037867705774533549796051830874276788303564142354289",
            ),
        ),
        (
            Some(BigInt::from(1875725156269u64)),
            point(
                "2289838415268637141520513488810700307271997689754194419801660042241556276072",
                "20343840066414458489901414625626024399915984316789890697596908279792574878050",
                "20491858436579240604579726516165754374316082497044876231370818981788885861728",
                "15718810766284456241270174784176353057618881611734664827663928246262579178168",
            ),
        ),
        (
            Some(large_order()),
            point(
                "3872794501934505599737717565494147120172951447925606352508570574340421256517",
                "17206663593482922203986143927353354052656625556822137682489363374009797586738",
                "3407237486693709474067997143574287105221668184060509805262598904761727064231",
                "10953422586519882933163816594025465516830992812910385044558380733846179763505",
            ),
        ),
        (
            None,
            point(
                "19974763377648819826340724986370432150060698532589812199810047327483801988852",
                "13758865295177977346249424499186594001765199271824762372862274351184619919189",
                "1339171964388596199918839740806201823179157739759348149067788207802041435282",
                "18155049543621767736690253161980101990509663820526455685159627627137370137292",
            ),
        ),
    ]
}

fn rng() -> StdRng {
    StdRng::seed_from_u64(168)
}

/// A strong probable-prime test to the first twelve primes.
fn is_prime(n: &BigInt) -> bool {
    let n = n.to_biguint().unwrap();
    let one = BigUint::from(1u8);
    let n_minus_one = &n - &one;
    let twos = n_minus_one.trailing_zeros().unwrap();
    let odd = &n_minus_one >> twos;
    [2u8, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37]
        .iter()
        .all(|&base| {
            let mut y = BigUint::from(base).modpow(&odd, &n);
            if y == one || y == n_minus_one {
                return true;
            }
            for _ in 1..twos {
                y = &y * &y % &n;
                if y == n_minus_one {
                    return true;
                }
            }
            false
        })
}

/// The tests below take a point's order apart prime by prime, so the five have to be primes.
#[test]
fn the_orders_are_prime() {
    for order in cofactor_primes() {
        assert!(is_prime(&order));
    }
    assert!(is_prime(&r()));
    assert!(is_prime(&q()));
    // The test is not vacuous: products of the primes fail it.
    assert!(!is_prime(&(BigInt::from(10069u64) * 5864401u64)));
    assert!(!is_prime(&h()));
}

#[test]
fn the_parameter_gives_the_moduli() {
    let be = |n: U256| {
        let mut bytes = [0u8; 32];
        n.to_big_endian(&mut bytes).unwrap();
        BigInt::from_bytes_be(Sign::Plus, &bytes)
    };
    assert_eq!(q(), be(Fq::modulus()));
    assert_eq!(r(), be(Fr::modulus()));
    assert_eq!(BN_X.ilog2(), 62);
}

/// The integers behind the test, for both directions: see `G2Params::is_in_subgroup`.
#[test]
fn the_integers_of_the_subgroup_test() {
    let (x, q, r, t, h) = (x(), q(), r(), t(), h());

    // (x + 1) + x psi + x psi^2 - 2x psi^3, reduced by psi^2 = t psi - q to a + b psi.
    let (mut a, mut b) = (BigInt::from(0), BigInt::from(0));
    for coefficient in [-2 * &x, x.clone(), x.clone(), &x + 1] {
        // (a + b psi) psi + c = (c - b q) + (a + b t) psi
        (a, b) = (coefficient - &b * &q, &a + &b * &t);
    }
    let n = (&a * &a + &a * &b * &t + &b * &b * &q)
        .to_biguint()
        .unwrap();
    let points = (&h * &r).to_biguint().unwrap();

    // What kills a point that passes, and what kills every point, share r and nothing else.
    // Example 1 of eprint 2022/348 has this for every curve of the family whose parameter is
    // not 5422 modulo 21961.
    assert_ne!(BN_X % 21961, 5422);
    assert_eq!(gcd(n, points), r.to_biguint().unwrap());
    // psi is the multiplication by q on the group.
    assert_eq!((&a + &b * &q) % &r, BigInt::from(0));
    assert_eq!(
        (&x + 1 + &x * &q + &x * q.pow(2) - 2 * &x * q.pow(3)) % &r,
        BigInt::from(0)
    );
    // The group is all of the curve's points that r kills.
    assert_ne!(&h % &r, BigInt::from(0));
    assert_eq!(
        SMALL_ORDERS.iter().fold(h.clone(), |rest, &order| {
            assert_eq!(&rest % order, BigInt::from(0));
            rest / order
        }),
        large_order()
    );
}

#[test]
fn the_curve_has_h_times_r_points() {
    let rng = &mut rng();
    let points = h() * r();
    for _ in 0..5 {
        let p = curve_point(rng);
        assert!(mul(&p, &points).is_zero());
        assert!(!mul(&p, &r()).is_zero());
        assert!(!mul(&p, &h()).is_zero());
    }

    // That h * r kills every point leaves its divisors open. A point of order exactly h * r
    // closes them: the number of points is a multiple of that order within 2q of q^2 + 1, and
    // h * r, which is above 4q, has one multiple there.
    let mut primes = cofactor_primes().to_vec();
    primes.push(r());
    let p = loop {
        let p = curve_point(rng);
        if primes.iter().all(|l| !mul(&p, &(&points / l)).is_zero()) {
            break p;
        }
    };
    assert!(mul(&p, &points).is_zero());
    let (q, one) = (q(), BigInt::from(1));
    let middle: BigInt = &q * &q + &one;
    let reach: BigInt = &q + &q;
    assert!(&middle - &reach <= points && points <= &middle + &reach);
    assert!(points > &reach + &reach);
}

#[test]
fn psi_is_the_same_map_on_affine_and_jacobian_coordinates() {
    let rng = &mut rng();
    for _ in 0..20 {
        // A sum, for a z that is not one.
        let p = curve_point(rng) + curve_point(rng);
        assert_eq!(
            p.psi().to_affine().unwrap(),
            p.to_affine().unwrap().mul_by_q()
        );
        assert!(on_curve(&p.psi()));
    }
    assert!(G2::zero().psi().is_zero());
}

#[test]
fn psi_is_additive_and_satisfies_its_quadratic() {
    let rng = &mut rng();
    for _ in 0..10 {
        let (p, s) = (curve_point(rng), curve_point(rng));
        assert_eq!((p + s).psi(), p.psi() + s.psi());
        // psi^2 - [t] psi + [q] = 0
        assert!((p.psi().psi() + mul(&p.psi(), &-t()) + mul(&p, &q())).is_zero());
    }
}

#[test]
fn psi_multiplies_the_group_by_q() {
    let rng = &mut rng();
    let q_mod_r = Fr::from_str(&(q() % r()).to_string()).unwrap();
    assert_eq!(G2::one().psi(), G2::one() * q_mod_r);
    for _ in 0..10 {
        let p = group_point(rng);
        assert_eq!(p.psi(), p * q_mod_r);
    }
}

#[test]
fn mul_by_x_multiplies_by_x() {
    let rng = &mut rng();
    let x_in_fr = Fr::from_str(&BN_X.to_string()).unwrap();
    for _ in 0..10 {
        let p = group_point(rng);
        assert_eq!(p.mul_by_x(), p * x_in_fr);
        let p = curve_point(rng);
        assert_eq!(p.mul_by_x(), mul(&p, &x()));
    }
    for order in cofactor_primes() {
        let p = point_of_order(rng, &order);
        assert_eq!(p.mul_by_x(), mul(&p, &(x() % &order)));
    }
    assert!(G2::zero().mul_by_x().is_zero());
}

/// Every point here is tested twice: by the test, and by the definition.
#[track_caller]
fn assert_membership(p: &G2, expected: bool) {
    assert_eq!(killed_by_r(p), expected, "the definition");
    assert_eq!(G2Params::is_in_subgroup(p), expected, "the test");
}

#[test]
fn the_subgroup_test_takes_the_group() {
    let rng = &mut rng();
    assert_membership(&G2::zero(), true);
    assert_membership(&G2::one(), true);
    assert_membership(&-G2::one(), true);
    assert_membership(&G2::one().double(), true);
    for _ in 0..50 {
        assert_membership(&group_point(rng), true);
    }
    // The group as the multiples of h in the curve.
    for _ in 0..5 {
        let p = mul(&curve_point(rng), &h());
        assert!(!p.is_zero());
        assert_membership(&p, true);
    }
}

#[test]
fn the_subgroup_test_refuses_the_rest_of_the_curve() {
    let rng = &mut rng();
    for _ in 0..50 {
        assert_membership(&curve_point(rng), false);
    }
    // Sums: a z that is not one.
    for _ in 0..10 {
        assert_membership(&(curve_point(rng) + group_point(rng)), false);
    }
    // Points whose order divides h.
    for _ in 0..5 {
        assert_membership(&mul(&curve_point(rng), &r()), false);
    }
}

#[test]
fn the_subgroup_test_refuses_the_points_of_each_prime_order() {
    let rng = &mut rng();
    for order in cofactor_primes() {
        for _ in 0..3 {
            let outside = point_of_order(rng, &order);
            assert_membership(&outside, false);
            assert_membership(&outside.double(), false);
            assert_membership(&-outside, false);
            // A point of the group moved by one of that order.
            assert_membership(&(group_point(rng) + outside), false);
            assert_membership(&(G2::one() + outside), false);
        }
    }
}

/// A point of the curve is a sum of one part for each of the five primes in `h * r`, and it is
/// in the group when the part of order `r` is the only one there. Every choice of parts.
#[test]
fn the_subgroup_test_decides_every_kind_of_point() {
    let rng = &mut rng();
    let primes = cofactor_primes();
    for _ in 0..3 {
        for parts in 1u32..32 {
            let mut p = if parts & 1 == 1 {
                group_point(rng)
            } else {
                G2::zero()
            };
            for (i, order) in primes.iter().enumerate() {
                if parts & (2 << i) != 0 {
                    p += point_of_order(rng, order);
                }
            }
            assert_membership(&p, parts == 1);
        }
    }
}

#[test]
fn the_subgroup_test_refuses_the_points_from_elsewhere() {
    let rng = &mut rng();
    for (order, p) in points_from_elsewhere() {
        assert!(on_curve(&p));
        if let Some(order) = order {
            assert!(mul(&p, &order).is_zero());
        }
        assert_membership(&p, false);
        assert_membership(&(group_point(rng) + p), false);
    }
}

#[test]
fn new_takes_the_group_and_refuses_the_rest() {
    let rng = &mut rng();
    let affine = |p: &G2| {
        let p = p.to_affine().unwrap();
        AffineG2::new(*p.x(), *p.y())
    };

    assert!(affine(&G2::one()).is_ok());
    for _ in 0..10 {
        let p = group_point(rng);
        assert_eq!(affine(&p).unwrap(), p.to_affine().unwrap());
    }

    for (_, p) in points_from_elsewhere() {
        assert!(matches!(affine(&p), Err(Error::NotInSubgroup)));
        assert!(matches!(
            affine(&(group_point(rng) + p)),
            Err(Error::NotInSubgroup)
        ));
    }
    for _ in 0..10 {
        assert!(matches!(
            affine(&curve_point(rng)),
            Err(Error::NotInSubgroup)
        ));
    }

    // Off the curve: the group is not asked.
    let p = G2::one().to_affine().unwrap();
    assert!(matches!(
        AffineG2::new(*p.x(), *p.y() + Fq2::one()),
        Err(Error::NotOnCurve)
    ));
}
