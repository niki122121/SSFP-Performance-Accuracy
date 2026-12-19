pub global MAX: Fraction = Fraction { sign: true, num: 3050913689, den: 1 };
pub global MIN: Fraction = Fraction { sign: false, num: 3050913689, den: 1 };
pub global ZERO: Fraction = Fraction { sign: true, num: 0, den: 1 };
pub global ONE: Fraction = Fraction { sign: true, num: 1, den: 1 };
pub global NEGATIVE_ONE: Fraction = Fraction { sign: false, num: 1, den: 1 };

pub struct Fraction {
    pub sign: bool,
    pub num: u32,
    pub den: u32,
}


// Create a Fraction type variable without lenghtier code
pub fn toFraction(s: bool, n: u32, d: u32) -> Fraction {
    assert (d != 0);
    let fr = Fraction {
        sign: s,
        num: n,
        den: d,
    };
    fr
}


// Swaps the numerator and denominator
pub fn invertFraction(f: Fraction) -> Fraction {
    assert (f.num != 0);
    let fr = Fraction {
        sign: f.sign,
        num: f.den,
        den: f.num,
    };
    fr
}

// Changes the Sign of the Fraction
pub fn signChangeFraction(f: Fraction) -> Fraction {
    let fr = Fraction {
        sign: !f.sign,
        num: f.num,
        den: f.den,
    };
    fr
}


// Multiplies two fractions
pub fn multiplyFraction(f1: Fraction, f2: Fraction) -> Fraction {
    let mut an = ((f1.num) as u128);
    let mut ad = ((f1.den) as u128);
    let mut bn = ((f2.num) as u128);
    let mut bd = ((f2.den) as u128);
    let mut m = f1;
    let mut n = f2;
    

    if ((an*bn > ((2000000000) as u128)) | (ad*bd > ((2000000000) as u128))) {
        m = reduceFraction(m);
        n = reduceFraction(n);
    }

    an = ((m.num) as u128);
    ad = ((m.den) as u128);
    bn = ((n.num) as u128);
    bd = ((n.den) as u128);

    
    if ((an*bn > ((2000000000) as u128)) | (ad*bd > ((2000000000) as u128))) {
        let mut c = Fraction{ sign: m.sign, num: m.num, den: n.den};
        let mut d = Fraction{ sign: n.sign, num: n.num, den: m.den};
        c = reduceFraction(c);
        d = reduceFraction(d);
        an = ((c.num) as u128);
        ad = ((c.den) as u128);
        bn = ((d.num) as u128);
        bd = ((d.den) as u128);
    }

    
    let mut ddd = (an*bn)/(ad*bd);
    let mut factor = ((1) as u128);
    for i in 1..5{
        if ddd*((10) as u128) < ((2000000000) as u128) {
            factor *= ((10) as u128);
            ddd = ddd * ((10) as u128);
        }
    }
    
    if ((an*bn > ((2000000000) as u128)) | (ad*bd > ((2000000000) as u128))) {
        let fx: u32 = ((factor) as u32);
        let np: u32 = (((an*bn*factor)/(ad*bd)) as u32);
        let fr = Fraction{
            sign: (f1.sign == f2.sign),
            num: np,
            den: fx,
        };
        fr
        
    }
    else {
        let fr = Fraction {
            sign: (m.sign == n.sign),
            num: m.num*n.num,
            den: m.den*n.den,
        };
        fr
        
    }
    
    
}

// Divides the first fraction by the second and outputs the quotient
pub fn divideFraction(f1: Fraction, f2: Fraction) -> Fraction {
    assert (f2.num != 0);
    let f3 = Fraction {
        sign: f2.sign,
        num: f2.den,
        den: f2.num,
    };
    let fr = multiplyFraction(f1, f3);
    
    fr
}

// this method will only work till numerator and denominator values are under 100
// this has been set for efficiency reasons, and will be modified once the Noir team
// can implement dynamic limit for loops
pub fn reduceFraction(f: Fraction) -> Fraction {
    let mut a = f.num;
    let mut b = f.den;
    let mut min: u32 = 0;
    let mut j: u32 = 1;
    let mut gcd = 1;
    if a > b {
        min = b;
    }
    else {
        min = a;
    }
    
    for i in 2..100{
        j = i as u32;
        if (j <= min){
            if (a%j == 0) & (b%j == 0){
                gcd = j;
            }
        }
    }
    
    
    let fr = Fraction {
        sign: f.sign,
        num: f.num/gcd,
        den: f.den/gcd,
    };
    fr
}


// Adds two fractions
pub fn addFraction(f1: Fraction, f2: Fraction) -> Fraction {
    let mut an = ((f1.num) as u128);
    let mut ad = ((f1.den) as u128);
    let mut bn = ((f2.num) as u128);
    let mut bd = ((f2.den) as u128);
    let mut m = f1;
    let mut n = f2;

    if f1.sign == f2.sign {
       
        if ((ad*bd > ((2000000000) as u128)) | ((an*bd + ad*bn) > ((2000000000) as u128)) | ((an*bd) > ((2000000000) as u128)) | ((ad*bn) > ((2000000000) as u128))){
            m = reduceFraction(m);
            n = reduceFraction(n);
        }
        an = ((m.num) as u128);
        ad = ((m.den) as u128);
        bn = ((n.num) as u128);
        bd = ((n.den) as u128);
        if ((ad*bd > ((2000000000) as u128)) | ((an*bd + ad*bn) > ((2000000000) as u128)) | ((an*bd) > ((2000000000) as u128)) | ((ad*bn) > ((2000000000) as u128))){
            let mut ddd = (an*bd + ad*bn)/(ad*bd);
            let mut factor = ((1) as u128);
            for i in 1..5{
                if ddd*((10) as u128) < ((2000000000) as u128) {
                    ddd *= ((10) as u128);
                    factor *= ((10) as u128);
                }
            }
            let np: u32 = ((((an*bd + ad*bn)*factor)/(ad*bd)) as u32);
            let fx: u32 = ((factor) as u32);
            let fr = Fraction {
                sign: f1.sign,
                num: np,
                den: fx, 
            };
            fr
        }
        else {
            let fr = Fraction {
                sign: f1.sign,
                num: (m.num*n.den + n.num*m.den),
                den: m.den*n.den,
            };
            fr
        }
        
        
    }
    else {

        if ((an*bd) > (bn*ad)){
            if ((ad*bd > ((2000000000) as u128)) | ((an*bd - ad*bn) > ((2000000000) as u128)) | ((an*bd) > ((2000000000) as u128))){
                m = reduceFraction(m);
                n = reduceFraction(n);
            }
            an = ((m.num) as u128);
            ad = ((m.den) as u128);
            bn = ((n.num) as u128);
            bd = ((n.den) as u128);
            
            if ((ad*bd > ((2000000000) as u128)) | ((an*bd - ad*bn) > ((2000000000) as u128)) | ((an*bd) > ((2000000000) as u128))){
                let mut ddd = (an*bd - ad*bn)/(ad*bd);
                let mut factor = ((1) as u128);
                for i in 1..5{
                    if ddd*((10) as u128) < ((2000000000) as u128) {
                        ddd *= ((10) as u128);
                        factor *= ((10) as u128);
                    }
                }
                let np: u32 = ((((an*bd - ad*bn)*factor)/(ad*bd)) as u32);
                let fx: u32 = ((factor) as u32);
                let fr = Fraction {
                    sign: f1.sign,
                    num: np,
                    den: fx, 
                };
                fr
            }
            else {
                let fr = Fraction {
                    sign: f1.sign,
                    num: (m.num*n.den - n.num*m.den),
                    den: m.den*n.den,
                };
                fr
            }
        }
        else {
            if ((ad*bd > ((2000000000) as u128)) | ((bn*ad - bd*an) > ((2000000000) as u128)) | ((bn*ad) > ((2000000000) as u128))){
                m = reduceFraction(m);
                n = reduceFraction(n);
            }
            an = ((m.num) as u128);
            ad = ((m.den) as u128);
            bn = ((n.num) as u128);
            bd = ((n.den) as u128);
            if ((ad*bd > ((2000000000) as u128)) | ((bn*ad - bd*an) > ((2000000000) as u128)) | ((bn*ad) > ((2000000000) as u128))){
                let mut ddd = (bn*ad - bd*an)/(ad*bd);
                let mut factor = ((1) as u128);
                for i in 1..5{
                    if ddd*((10) as u128) < ((2000000000) as u128) {
                        ddd *= ((10) as u128);
                        factor *= ((10) as u128);
                    }
                }
                let np: u32 = ((((bn*ad - bd*an)*factor)/(ad*bd)) as u32);
                let fx: u32 = ((factor) as u32);
                let fr = Fraction {
                    sign: f2.sign,
                    num: np,
                    den: fx, 
                };
                fr
            }
            else {
                let fr = Fraction {
                    sign: f2.sign,
                    num: (n.num*m.den - m.num*n.den),
                    den: m.den*n.den,
                };
                fr
            }
        }
    }
}


// Subtracts the second fraction from the first
pub fn subtractFraction(f1: Fraction, f2: Fraction) -> Fraction {
    let f3 = Fraction {
        sign: !f2.sign,
        num: f2.num,
        den: f2.den,
    };
    let fr = addFraction(f1, f3);
    
    fr
}





// if a > b return 1
// if a < b return 2
// if a == b return 0
pub fn compareFraction(f1: Fraction, f2: Fraction) -> u32 {
    if ((f1.num == f2.num) & (f1.num == 0)){
        0
    }
    else {
        if (f1.sign != f2.sign){
            if (f1.sign){
                1
            }
            else {
                2
            }
        }
        else {
            
            if ((f1.num*f2.den) > (f2.num*f1.den)){
                if (f1.sign){
                    1
                }
                else {
                    2
                }
            }
            else {
                
                if ((f1.num*f2.den) != (f2.num*f1.den)){
                    if (f1.sign){
                        2
                    }
                    else {
                        1
                    }
                }
                else {
                    0
                }
                
            }
            
        }
    }
    
}


// Multiplies a fraction by itself
pub fn squareFraction(f: Fraction) -> Fraction {
    let fr = multiplyFraction(f, f);
    fr
}


// Multiplies a fraction by itself, then again by itself
pub fn cubeFraction(f: Fraction) -> Fraction {
    let fr = Fraction {
        sign: f.sign,
        num: f.num*f.num*f.num,
        den: f.den*f.den*f.den,
    };
    fr
}

// Only a helper function for trigonometric computations
// Warning: Do NOT fork and remove the assert limits. It will crash your machine for big values
pub fn powerSmallFraction(f: Fraction, k: u8) -> Fraction {
    assert (k >= 1);
    assert (k < 10);
    assert ((f.num * 7) <= (11 * f.den));
    let mut n = ((f.num) as u128);
    let mut d = ((f.den) as u128);
    if f.den > 10000 {
        n = (n*((10000) as u128))/d;
        d = ((10000) as u128);
    }
    if n == ((0) as u128){
        let fr = Fraction {
            sign: true,
            num: 0,
            den: 1,
        };
        fr
    }
    else {
        let mut nprod = ((1) as u128);
        let mut dprod = ((1) as u128);
        let mut s = true;
        if ((!f.sign) & (k % 2 == 1)){
            s = false;
        }
        for i in 1..10 {
            if i as u8 <= k {
                nprod = nprod * n;
                dprod = dprod * d;
            }
        }
        let new_num: u32 = (((nprod*((10000) as u128))/dprod) as u32);
        let fr = Fraction {
            sign: s,
            num: new_num,
            den: 10000,
        };
        fr

    }
}


// Adds 1 to the fraction
pub fn incrFraction(f: Fraction) -> Fraction {
    let inc = Fraction {
        sign: true,
        num: 1,
        den: 1,
    };
    let fr = addFraction(f, inc);
    fr
}


// Subtracts 1 from the fraction
pub fn decrFraction(f: Fraction) -> Fraction {
    let dec = Fraction {
        sign: true,
        num: 1,
        den: 1,
    };
    let fr = subtractFraction(f, dec);
    fr
}


// Returns true if the fraction can be represented as an Integer
pub fn isInteger(f: Fraction) -> bool {
    if f.num == 0 {
        true
    }
    else {
        if (f.num % f.den == 0) {
            true
        }
        else {
            false
        }
    }
    
}


// Returns true if the fraction can NOT be represented as an Integer
pub fn isNotInteger(f: Fraction) -> bool {
    if f.num == 0 {
        false
    }
    else {
        if (f.num % f.den == 0) {
            false
        }
        else {
            true
        }
    }
    
}


// Returns the closest but smaller Integer to the Given Fraction, but typecast to Fraction for convenience
pub fn floor(f: Fraction) -> Fraction {
    let q = f.num/f.den;
    if (q * f.den == f.num){
        let fr = Fraction{
            sign: f.sign,
            num: f.num,
            den: f.den,
        };
        fr
    }
    else {
        if f.sign {
            let fr = Fraction{
                sign: f.sign,
                num: q,
                den: 1,
            };
            fr    
        }
        else {
            let fr = Fraction{
                sign: f.sign,
                num: q + 1,
                den: 1,
            };
            fr 
        }
        
    }
}

// Returns the closest but greater Integer to the Given Fraction, but typecast to Fraction for convenience
pub fn ceiling(f: Fraction) -> Fraction {
    let q = f.num/f.den;
    if (q * f.den == f.num){
        let fr = Fraction{
            sign: f.sign,
            num: f.num,
            den: f.den,
        };
        fr
    }
    else {
        if f.sign {
            let fr = Fraction{
                sign: f.sign,
                num: q + 1,
                den: 1,
            };
            fr    
        }
        else {
            let fr = Fraction{
                sign: f.sign,
                num: q,
                den: 1,
            };
            fr 
        }
        
    }
}


// returns the approximate square root of the Fraction
// passes refers to the number of iterations run to add more precision
// for num and den < 10000, passes = 10 is a good choice
// for num or den > 10000, passes = 15 is reasonable
// it should be noted that more passes lead to more gas usage, hence a tradeoff 
// between precision and viability is recommended 
pub unconstrained fn sqrt(x: Fraction, passes: u8) -> Fraction {
    assert((x.sign != false) | (x.num == 0));
    if x.num == 0 {
        x
    }
    else {
        let mut sqrt_approx = Fraction {
            sign: true,
            num: (x.num + 1)/2,
            den: x.den,
        };
        
        let p = ((x.num) as u128);
        let q = ((x.den) as u128);

        let mut c_init = ((sqrt_approx.num) as u128);
        let mut d_init = ((sqrt_approx.den) as u128);

        let mut c = c_init;
        let mut d = d_init;


        for i in 0..passes {
            c = (q*c_init*c_init + p*d_init*d_init);
            d = ((2) as u128)*q*c_init*d_init;
            c_init = (c*((1000000) as u128))/d;
            d_init = ((1000000) as u128);
        }

        let numx: u32 = ((c_init) as u32);
        let fr = Fraction {
            sign: true,
            num: numx,
            den: 1000000,
        };
        fr  
    }
    
}


// an approximation of the Sine function using the Taylor series
// since pi is not "exactly" equal to 22/7, the results are only an approximation (4 decimal digits)
pub fn sin(x: Fraction) -> Fraction {
    let max = Fraction {
        sign: true,
        num: 44,
        den: 7,
    };
    assert (compareFraction(max, x) <= 1);
    assert (compareFraction(x, ZERO) <= 1);
    let mut f = x;
    let mut flag = true;
    let quart = Fraction {
        sign: true,
        num: 11,
        den: 7,
    };
    let mid = Fraction {
        sign: true,
        num: 22,
        den: 7,
    };
    let th_quart = Fraction {
        sign: true,
        num: 33,
        den: 7,
    };
    if (compareFraction(max, x) <= 1){
        f = subtractFraction(max, x);
        flag = false;
    }
    if (compareFraction(th_quart, x) <= 1){
        let f2 = subtractFraction(th_quart, x);
        f = subtractFraction(quart, f2);
        flag = false;
    }
    if (compareFraction(mid, x) <= 1){
        f = subtractFraction(mid, x);
        flag = true;
    }
    if (compareFraction(quart, x) <= 1){
        f = x;
        flag = true;
    }
    let mut sum = ZERO;
    
    let t1 = f;
    let t2 = divideFraction(powerSmallFraction(f, 3), toFraction(true, 6, 1));
    let t3 = divideFraction(powerSmallFraction(f, 5), toFraction(true, 120, 1));
    let t4 = divideFraction(powerSmallFraction(f, 7), toFraction(true, 5040, 1));
    let t5 = divideFraction(powerSmallFraction(f, 9), toFraction(true, 362880, 1));

    let s1 = addFraction(addFraction(t3, t5), t1);
    let s2 = addFraction(t2, t4);

    sum = subtractFraction(s1, s2);

    

    if (flag != sum.sign) {
        sum = signChangeFraction(sum);
    }
    if sum.num == 0 {
        sum.sign = true;
    }
    sum
}


// an approximation of the Cosine function using the Taylor series
// since pi is not "exactly" equal to 22/7, the results are only an approximation (4 decimal digits)
pub fn cos(x: Fraction) -> Fraction {
    let max = Fraction {
        sign: true,
        num: 44,
        den: 7,
    };
    assert (compareFraction(max, x) <= 1);
    assert (compareFraction(x, ZERO) <= 1);
    let mut f = x;
    let mut flag = true;
    let quart = Fraction {
        sign: true,
        num: 11,
        den: 7,
    };
    let mid = Fraction {
        sign: true,
        num: 22,
        den: 7,
    };
    let th_quart = Fraction {
        sign: true,
        num: 33,
        den: 7,
    };
    if (compareFraction(max, x) <= 1){
        f = subtractFraction(max, x);
        flag = true;
    }
    if (compareFraction(th_quart, x) <= 1){
        let f2 = subtractFraction(th_quart, x);
        f = subtractFraction(quart, f2);
        flag = false;
    }
    if (compareFraction(mid, x) <= 1){
        f = subtractFraction(mid, x);
        flag = false;
    }
    if (compareFraction(quart, x) <= 1){
        f = x;
        flag = true;
    }
    
    let mut sum = ONE;
   
    let t1 = toFraction(true, 1, 1);
    let t2 = divideFraction(powerSmallFraction(f, 2), toFraction(true, 2, 1));
    let t3 = divideFraction(powerSmallFraction(f, 4), toFraction(true, 24, 1));
    let t4 = divideFraction(powerSmallFraction(f, 6), toFraction(true, 720, 1));
    let t5 = divideFraction(powerSmallFraction(f, 8), toFraction(true, 40320, 1));

    let s1 = addFraction(addFraction(t3, t1), t5);
    let s2 = addFraction(t2, t4);

    sum = subtractFraction(s1, s2);

    
    
    if (flag != sum.sign){
        sum = signChangeFraction(sum);
    }
    if sum.num == 0 {
        sum.sign = true;
    }
    sum
}
