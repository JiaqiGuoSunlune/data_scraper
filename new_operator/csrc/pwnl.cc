/**************************************************************************************************
header includes
**************************************************************************************************/

#include "pwnl.hh"
#include <math.h>

namespace gem5
{
    namespace RiscvISA
    {
#if 0
        //[to do]
        enum pwnl_type
        {
            PWNL_EXP = 0,
            PWNL_RECIP,
            PWNL_RSQRT,
            PWNL_MAX = 15
        }
#endif
        /*
        const variable def : 16 uniform segments
        exp -> [0.5,1)
        recip,rsqrt -> [1,2)
        ln -> [0.25,0.5]
        */
        const float f32_exp_breaks[17] =
        {
            0.5 , 0.53125 , 0.5625 , 0.59375 , 0.625 , 0.65625 , 0.6875 , 0.71875 , 0.75 , 0.78125 ,
            0.8125 , 0.84375 , 0.875 , 0.90625 , 0.9375 , 0.96875 , 1.0
        };
        const float f32_exp_slopes[16] =
        {
            2.83311963 , 2.95849911 , 3.08949738 , 3.22627729 , 3.36911782 , 3.51828114 , 3.67404883 , 3.83671288 , 4.00657863 ,
            4.18396523 , 4.36920446 , 4.56264847 , 4.76464378 , 4.97563146 , 5.19577647 , 5.42635443
        };
        const float f32_exp_intercepts[16] =
        {
            0.58312641 , 0.51651856 , 0.44283203 , 0.36161897 , 0.27234363 , 0.1744552 , 0.06736491 , -0.04954987 , -0.17694918 ,
            -0.31553246 , -0.46603934 , -0.62925772 , -0.80600362 , -0.9972112 , -1.20359715 , -1.42696955
        };
        /*
        the paraments of recip are calibrated
        */
        const float f32_recip_breaks[17] =
        {
            1 , 1.0625 , 1.125 , 1.1875 , 1.25 , 1.3125 , 1.375 , 1.4375 , 1.5 , 1.5625 , 1.625 , 1.6875 ,
            1.75 , 1.8125 , 1.875 , 1.9375 , 2
        };
        const float f32_recip_slopes[16] =
        {
            -0.941101193428040 , -0.836550593376160 , -0.748541414737701 , -0.673591732978821 , -0.609388113021851 , -0.554366886615753 ,
            -0.505942225456238 , -0.463812112808228 , -0.426726400852203 , -0.393885165452957 , -0.364656895399094 , -0.338693588972092 ,
            -0.315442651510239 , -0.294256508350372 , -0.275382936000824 , -0.257421702146530
        };
        const float f32_recip_intercepts[16] =
        {
            1.940654158592224 , 1.829636335372925 , 1.730680942535400 , 1.641723990440369 , 1.561499953269958 , 1.489322662353516 ,
            1.422769308090210 , 1.362228631973267 , 1.306624531745911 , 1.255326867103577 , 1.207843065261841 , 1.164045333862305 ,
            1.123374462127686 , 1.084986805915833 , 1.049610972404480 , 1.014809727668762
        };
        const float f32_rsqrt_breaks[17] =
        {
            1 , 1.0625 , 1.125 , 1.1875 , 1.25 , 1.3125 , 1.375 , 1.4375 , 1.5 , 1.5625 , 1.625 , 1.6875 ,
            1.75 , 1.8125 , 1.875 , 1.9375 , 2
        };
        const float f32_rsqrt_slopes[16] =
        {
            -0.47738126 , -0.436833 , -0.40198542 , -0.37146238 , -0.34463472 , -0.32088178 , -0.2997383 , -0.2808182 , -0.26380789 ,
            -0.2484479 , -0.23452249 , -0.22185095 , -0.21028037 , -0.19968272 , -0.18994211 , -0.18098359
        };
        const float f32_rsqrt_intercepts[16] =
        {
           1.47714773 , 1.43406521 , 1.39486168 , 1.35861557 , 1.32508099 , 1.29390526 , 1.26483297 , 1.23763532 , 1.21211987 , 1.18811988 ,
           1.16549108 , 1.14410786 , 1.12385935 , 1.10465111 , 1.08638747 , 1.06903033 };
        const float f32_ln_breaks[17] =
        {
            0.25 , 0.265625 , 0.28125 , 0.296875 , 0.3125 , 0.328125 , 0.34375 , 0.359375 , 0.375 , 0.390625 ,
            0.40625 , 0.421875 , 0.4375 , 0.453125 , 0.46875 , 0.484375 , 0.5
        };
        const float f32_ln_slopes[16] =
        {
            3.87853137 , 3.65589828 , 3.45868392 , 3.28131407 , 3.12133692 , 2.97620622 , 2.84397653 , 2.72299317 ,
            2.61188222 , 2.50948225 , 2.41480765 , 2.3270165 , 2.24538265 , 2.16928734 , 2.09815921 , 2.0316255
        };
        const float f32_ln_intercepts[16] =
        {
            -2.35561341 , -2.2964765 , -2.24100996 , -2.18835329 , -2.13836043 , -2.09073942 , -2.04528546 , -2.00180707 ,
            -1.96014046 , -1.92014047 , -1.88167891 , -1.84464202 , -1.80892721 , -1.77444653 , -1.74110522 , -1.70887795
        };
        typedef union { float32_t v; float f; } f32_u32i_t;

        /*
        constructor function
        */
        Vpwnl::Vpwnl() {};

        /*
         PartI: fp16 piece-wise non-linear
        */

        /*
        counting leading zero
        */
        int32_t
            clz(uint16_t x)
        {
            int32_t i;
            int32_t lz_cnt = 0;
            for (i = 15; i >= 0; i--)
            {
                int32_t bit = (x >> i) & 1;
                if (bit == 0)
                {
                    lz_cnt += 1;
                }
                else
                {
                    break;
                }
            }
            return lz_cnt;
        }
        int32_t
            clz(uint32_t x)
        {
            int32_t i;
            int32_t lz_cnt = 0;
            for (i = 31; i >= 0; i--)
            {
                int32_t bit = (x >> i) & 1;
                if (bit == 0)
                {
                    lz_cnt += 1;
                }
                else
                {
                    break;
                }
            }
            return lz_cnt;
        }
        /*
        piece-wise nonlinear exp preproc(fp16/bf16): get integer and fraction of log2(e)*x
        */
        void
            f16_exp_preproc(float32_t input, int32_t* p_int, float32_t* p_frac)
        {
            float32_t log2e;
            float32_t mul;
            float32_t point5;
            float32_t one;

            int32_t x_int;
            float32_t x_int_f;
            f32_u32i_t mul_f32_u32i;

            //log2e.f = 1.44269504;
            log2e.v = 0x3fb8aa3b;
            point5.v = 0x3F000000;
            one.v = 0x3F800000;

            mul = f32_mul(log2e, input);
            mul_f32_u32i.v = mul;

            x_int = floor(mul_f32_u32i.f);
            x_int_f = i32_to_f32(x_int);

            *p_int = x_int - 1;
            *p_frac = f32_sub(mul, x_int_f);//mul - x_int;
            *p_frac = f32_add(*p_frac, one);
            *p_frac = f32_mul(*p_frac, point5); // scale pwln input to [0.5,1)
        }

        /*
        piece-wise non-linear y = x*slopes+intercepts
        */
        float32_t
            pwnl_calc(float32_t input, float32_t* p_breaks, float32_t* p_slopes, float32_t* p_intercepts)
        {
            float32_t slope;
            float32_t intercept;
            int i;
            int idx = 15;
            float32_t result;
            for (i = 0; i < 16; i++)
            {
                float32_t breaks;
                breaks = p_breaks[i + 1];

                if (f32_lt(input, breaks))
                {
                    idx = i;
                    break;
                }
            }

            slope = p_slopes[idx];
            intercept = p_intercepts[idx];
            result = f32_add(f32_mul(input, slope), intercept);
            return result;
        }

        /*
        piece-wise non-linear for exp(x)
        */
        float16_t
            exp_proc(float16_t input, float32_t* p_breaks, float32_t* p_slopes, float32_t* p_intercepts)
        {
            int32_t x_int;
            float32_t x_frac;
            float32_t x_in = f16_to_f32(input);

            /*inf and nan proc*/
            {
                uint16_t value = input.v;
                uint16_t exp = (value >> 10) & 0x1f;
                uint16_t mant = value & 0x3ff;
                uint16_t sign = (value >> 15) & 1;
                if (exp == 0x1f)
                {
                    //nan
                    if (mant != 0)
                    {
                        return input;
                    }
                    else if (sign == 0) //+inf
                    {
                        return input;
                    }
                    else //-inf
                    {
                        float16_t result;
                        result.v = 0;
                        return result;
                    }
                }
            }

            //printf("input is : %f\n", x_in);
            //preproc
            f16_exp_preproc(x_in, &x_int, &x_frac);

            //pwnl
            float32_t result = pwnl_calc(x_frac, p_breaks, p_slopes, p_intercepts);

            //post proc
            f32_u32i_t exp2_f32_u32i;
            exp2_f32_u32i.f = (pow(2, x_int));
            result = f32_mul(result, exp2_f32_u32i.v);

            //printf("output is : %f\n", result);
            return f32_to_f16(result);
        }
        /*
        pwnl reciprocal reciprocal preproc: get mantissa and exp
        */
        void
            fp16_recip_rsqrt_preproc(uint32_t mant, int32_t exp, int32_t* p_exp, float32_t* p_frac)
        {
            uint32_t result_mant = 0;

            //get exponent
            exp = exp - 15;

            //normal value
            if (exp != -15)
            {
                result_mant = mant | 0x400;
            }
            else
            {
                if (mant != 0)
                {
                    //get sub-normal fraction
                    int32_t clz_cnt = clz((uint16_t)mant) - 6;
                    result_mant = mant << (clz_cnt + 1);
                    exp = exp - clz_cnt;
                }
            }
            f32_u32i_t y_frac_f32_u32i;


            y_frac_f32_u32i.f = result_mant * pow(2, -10);
            *p_exp = exp;
            *p_frac = y_frac_f32_u32i.v;

        }

        /*
        piece-wise non-linear for reciprocal(x)
        */
        float16_t
            recip_proc(float16_t input, float32_t* p_breaks, float32_t* p_slopes, float32_t* p_intercepts)
        {
            int32_t x_int;
            float32_t x_frac;
            uint16_t value = input.v;
            int32_t exp = (value >> 10) & 0x1f;
            uint32_t mant = value & 0x3ff;
            int32_t sign = (value >> 15) & 1;

            /*zero and nan proc*/
            {
                if (exp == 0x1f)
                {
                    //nan
                    if (mant != 0)
                    {
                        return input;
                    }
                    else //inf
                    {
                        float16_t result;
                        result.v = 0;
                        return result;
                    }
                }
                else if (exp == 0 && mant == 0) //div(0)
                {
                    float16_t result;
                    result.v = 0x7e00;
                    return result;
                }
            }


            //preproc
            fp16_recip_rsqrt_preproc(mant, exp, &x_int, &x_frac);

            //none zero branch
            //pwnl
            float32_t result = pwnl_calc(x_frac, p_breaks, p_slopes, p_intercepts);
            //post proc
            f32_u32i_t recip_xint;
            recip_xint.f = ((1 - 2 * sign) * pow(2, -x_int));
            result = f32_mul(result, recip_xint.v);
            return f32_to_f16(result);
        }

        /*
        piece-wise non-linear for rsqrt(x)
        */
        float16_t
            rsqrt_proc(float16_t input, float32_t* p_breaks, float32_t* p_slopes, float32_t* p_intercepts)
        {
            int32_t x_exp;
            float32_t x_frac;
            uint16_t value = input.v;
            int32_t  exp = int32_t((value >> 10) & 0x1f);
            uint32_t mant = uint32_t(value & 0x3ff);
            uint16_t sign = (value >> 15) & 1;

            /*zero and nan proc*/
            {
                if (exp == 0x1f)
                {
                    //nan
                    if (mant != 0)
                    {
                        return input;
                    }
                    else //inf
                    {
                        float16_t result;
                        result.v = 0;
                        return result;
                    }
                }
                else if (exp == 0 && mant == 0) //div(0)
                {
                    float16_t result;
                    result.v = 0x7e00;
                    return result;
                }
                else if (sign == 1)  //negative value, return error:nan
                {
                    float16_t result;
                    result.v = 0x7e00;
                    return result;
                }
            }
            //preproc
            fp16_recip_rsqrt_preproc(mant, exp, &x_exp, &x_frac);
            //none zero branch
            {
                //pwnl
                float32_t result = pwnl_calc(x_frac, p_breaks, p_slopes, p_intercepts);
                int result_exp = x_exp;
                //post proc
                if ((x_exp & 1) == 1)
                {
                    result_exp -= 1;
                }
                result_exp >>= 1;
                f32_u32i_t rsqrt_xint;
                rsqrt_xint.f = pow(2, -result_exp);
                if ((x_exp & 1) == 1)
                {
                    float sqrt2 = 0.70710678118654752440084436210485;
                    rsqrt_xint.f *= sqrt2;
                }
                result = f32_mul(result, rsqrt_xint.v);
                return f32_to_f16(result);
            }
        }
        /*
        pwnl ln preproc: get mantissa and exp
        */
        void
            fp16_ln_preproc(int32_t exp, uint32_t mant, int32_t* p_exp, float32_t* p_frac)
        {
            uint32_t result_mant = 0;

            //get exponent
            exp = exp - 15;

            //normal value
            if (exp != 15)
            {
                result_mant = mant | 0x400;
            }
            else
            {
                //get sub-normal fraction
                int32_t clz_cnt = clz((uint16_t)mant) - 6; // 9=16-7, mantissa only 7 bits
                result_mant = mant << (clz_cnt + 1);
                exp = exp - clz_cnt;
            }

            f32_u32i_t y_frac_f32_u32i;
            float32_t point25;
            point25.v = 0x3E800000;

            y_frac_f32_u32i.f = result_mant * pow(2, -10);
            *p_exp = exp;
            *p_frac = y_frac_f32_u32i.v;

            // scale to [0.25,0.5)
            *p_exp = exp + 2;
            *p_frac = f32_mul(y_frac_f32_u32i.v, point25);
        }

        /*
        piece-wise non-linear for ln(x)
        */
        float16_t
            ln_proc(float16_t input, float32_t* p_breaks, float32_t* p_slopes, float32_t* p_intercepts)
        {
            int32_t x_exp;
            float32_t x_frac;
            uint32_t value = input.v;
            int32_t  exp = int32_t((value >> 10) & 0x1f);
            uint32_t mant = uint32_t(value & 0x3ff);
            uint16_t sign = (value >> 15) & 1;

            /*zero and nan proc*/
            {

                if (sign == 1) //negative value, return error:nan
                {
                    float16_t result;
                    result.v = 0x7e00;
                    return result;
                }
                else if (exp == 0xff)
                {
                    //nan
                    if (mant != 0)
                    {
                        return input;
                    }
                    else //inf ln(inf) = inf
                    {
                        float16_t result;
                        result.v = 0x7c00;
                        return result;
                    }
                }
                else if (exp == 0 && mant == 0) //ln(x->0) = -inf
                {
                    float16_t result;
                    result.v = 0xfc00;
                    return result;
                }

            }
            //preproc
            fp16_ln_preproc(exp, mant, &x_exp, &x_frac);
            //none zero branch
            {
                //pwnl
                float32_t result = pwnl_calc(x_frac, p_breaks, p_slopes, p_intercepts);
                //post proc
                f32_u32i_t ln_temp;
                float ln2 = 0.69314718055994530941723212145818;
                ln_temp.f = (x_exp * ln2);
                result = f32_add(result, ln_temp.v);
                float16_t fp16_result = f32_to_f16(result);
                return fp16_result;
            }
        }

        /*
         PartII: fp32 piece-wise non-linear
        */

        /*
        piece-wise nonlinear exp preproc: get integer and fraction of log2(e)*x
        */
        void
            fp32_exp_preproc(float32_t input, int32_t* p_int, float32_t* p_frac)
        {
            float32_t log2e;
            float32_t mul;
            float32_t point5;
            float32_t one;

            int32_t x_int;
            float32_t x_int_f;
            f32_u32i_t mul_f32_u32i;

            //log2e.f = 1.44269504;
            log2e.v = 0x3fb8aa3b;
            point5.v = 0x3F000000;
            one.v = 0x3F800000;

            mul = f32_mul(log2e, input);
            mul_f32_u32i.v = mul;

            x_int = floor(mul_f32_u32i.f);
            x_int_f = i32_to_f32(x_int);

            *p_int = x_int - 1;
            *p_frac = f32_sub(mul, x_int_f);//mul - x_int;
            *p_frac = f32_add(*p_frac, one);
            *p_frac = f32_mul(*p_frac, point5); // scale pwl input to [0.5,1)
        }

        /*
        piece-wise non-linear for exp(x)
        */
        float32_t
            exp_proc(float32_t input, float32_t* p_breaks, float32_t* p_slopes, float32_t* p_intercepts)
        {
            int32_t x_int;
            float32_t x_frac;
            float32_t x_in = input;

            /*inf and nan proc*/
            {
                uint32_t value = input.v;
                uint32_t exp = (value >> 23) & 0xff;
                uint32_t mant = value & 0x7fffff;
                uint32_t sign = (value >> 31) & 1;
                if (exp == 0xff)
                {
                    //nan
                    if (mant != 0)
                    {
                        return input;
                    }
                    else if (sign == 0) //+inf
                    {
                        return input;
                    }
                    else //-inf
                    {
                        float32_t result;
                        result.v = 0;
                        return result;
                    }
                }
            }

            //printf("input is : %f\n", x_in);
            //preproc
            fp32_exp_preproc(x_in, &x_int, &x_frac);

            //pwnl
            float32_t result = pwnl_calc(x_frac, p_breaks, p_slopes, p_intercepts);

            //post proc
            f32_u32i_t exp2_f32_u32i;
            exp2_f32_u32i.f = (pow(2, x_int));
            result = f32_mul(result, exp2_f32_u32i.v);

            //printf("output is : %f\n", result);
            return result;
        }
        /*
        pwnl reciprocal reciprocal preproc: get mantissa and exp
        */
        void
            fp32_recip_rsqrt_preproc(int32_t exp, uint32_t mant, int32_t* p_exp, float32_t* p_frac)
        {
            uint32_t result_mant = 0;

            //get exponent
            exp = exp - 127;

            //normal value
            if (exp != -127)
            {
                result_mant = mant | 0x800000;
            }
            else
            {
                //get sub-normal fraction
                int32_t clz_cnt = clz((uint32_t)mant) - 9; // 9=32-23, mantissa only 23 bits
                result_mant = mant << (clz_cnt + 1);
                exp = exp - clz_cnt;
            }
            f32_u32i_t y_frac_f32_u32i;

            y_frac_f32_u32i.f = result_mant * pow(2, -23);
            *p_exp = exp;
            *p_frac = y_frac_f32_u32i.v;
        }

        /*
        piece-wise non-linear for reciprocal(x)
        */
        float32_t
            recip_proc(float32_t input, float32_t* p_breaks, float32_t* p_slopes, float32_t* p_intercepts)
        {
            int32_t x_int;
            uint32_t value = input.v;
            uint32_t exp = (value >> 23) & 0xff;
            uint32_t mant = value & 0x7fffff;
            uint32_t sign = (value >> 31) & 1;
            float32_t x_frac;

            /*zero inf and nan proc*/
            {
                if (exp == 0xff)
                {
                    //nan
                    if (mant != 0)
                    {
                        return input;
                    }
                    else //inf
                    {
                        float32_t result;
                        result.v = 0;
                        return result;
                    }
                }
                else if (exp == 0 && mant == 0) //div(0)
                {
                    float32_t result;
                    result.v = (sign << 31) | 0x7f800000;
                    return result;
                }
            }

            //preproc
            fp32_recip_rsqrt_preproc(exp, mant, &x_int, &x_frac);

            //none zero branch
            {
                //pwnl
                float32_t result = pwnl_calc(x_frac, p_breaks, p_slopes, p_intercepts);
                //post proc
                f32_u32i_t recip_xint;
                recip_xint.f = ((1 - 2 * (int32_t)sign) * pow(2, -x_int));
                result = f32_mul(result, recip_xint.v);
                return result;
            }
        }

        /*
        piece-wise non-linear for rsqrt(x)
        */
        float32_t
            rsqrt_proc(float32_t input, float32_t* p_breaks, float32_t* p_slopes, float32_t* p_intercepts)
        {
            int32_t x_exp;
            float32_t x_frac;
            uint32_t value = input.v;
            uint32_t exp = (value >> 23) & 0xff;
            uint32_t mant = value & 0x7fffff;
            uint32_t sign = (value >> 31) & 1;

            /*zero and nan proc*/
            {

                if (exp == 0xff)
                {
                    //nan
                    if (mant != 0)
                    {
                        return input;
                    }
                    else //inf
                    {
                        float32_t result;
                        result.v = 0;
                        return result;
                    }
                }
                else if (exp == 0 && mant == 0) //div(0),what if 0/0?
                {
                    float32_t result;
                    result.v = 0x7f800000;
                    return result;
                }
            }
            //preproc
            fp32_recip_rsqrt_preproc(exp, mant, &x_exp, &x_frac);
            //none zero branch
            {
                //pwnl
                float32_t result = pwnl_calc(x_frac, p_breaks, p_slopes, p_intercepts);
                int result_exp = x_exp;
                //post proc
                if ((x_exp & 1) == 1)
                {
                    result_exp -= 1;
                }
                result_exp >>= 1;
                f32_u32i_t rsqrt_xint;
                rsqrt_xint.f = pow(2, -result_exp);
                if ((x_exp & 1) == 1)
                {
                    float sqrt2 = 0.70710678118654752440084436210485;
                    rsqrt_xint.f *= sqrt2;
                }
                result = f32_mul(result, rsqrt_xint.v);
                return result;
            }
        }
        /*
       pwnl ln preproc: get mantissa and exp
       */
        void
            fp32_ln_preproc(int32_t exp, uint32_t mant, int32_t* p_exp, float32_t* p_frac)
        {
            uint32_t result_mant = 0;

            //get exponent
            exp = exp - 127;

            //normal value
            if (exp != -127)
            {
                result_mant = mant | 0x800000;
            }
            else
            {
                //get sub-normal fraction
                int32_t clz_cnt = clz((uint16_t)mant) - 9; // 9=16-7, mantissa only 7 bits
                result_mant = mant << (clz_cnt + 1);
                exp = exp - clz_cnt;
            }

            f32_u32i_t y_frac_f32_u32i;
            float32_t point25;
            point25.v = 0x3E800000;

            y_frac_f32_u32i.f = result_mant * pow(2, -23);
            *p_exp = exp;
            *p_frac = y_frac_f32_u32i.v;

            // scale to [0.25,0.5)
            *p_exp = exp + 2;
            *p_frac = f32_mul(y_frac_f32_u32i.v, point25);
        }

        /*
        piece-wise non-linear for ln(x)
        */
        float32_t
            ln_proc(float32_t input, float32_t* p_breaks, float32_t* p_slopes, float32_t* p_intercepts)
        {
            int32_t x_exp;
            float32_t x_frac;
            uint32_t value = input.v;
            uint32_t exp = (value >> 23) & 0xff;
            uint32_t mant = value & 0x7fffff;
            uint32_t sign = (value >> 31) & 1;

            /*zero and nan proc*/
            {

                if (sign == 1) //negative value, return error:nan
                {
                    float32_t result;
                    result.v = 0xFFC00000;
                    return result;
                }
                else if (exp == 0xff)
                {
                    //nan
                    if (mant != 0)
                    {
                        return input;
                    }
                    else //inf ln(inf) = inf
                    {
                        float32_t result;
                        result.v = 0x7F800000;
                        return result;
                    }
                }
                else if (exp == 0 && mant == 0) //ln(x->0) = -inf
                {
                    float32_t result;
                    result.v = 0xFF800000;
                    return result;
                }

            }
            //preproc
            fp32_ln_preproc(exp, mant, &x_exp, &x_frac);
            //none zero branch
            {
                //pwnl
                float32_t result = pwnl_calc(x_frac, p_breaks, p_slopes, p_intercepts);
                //post proc
                f32_u32i_t ln_temp;
                float ln2 = 0.69314718055994530941723212145818;
                ln_temp.f = (x_exp * ln2);
                result = f32_add(result, ln_temp.v);
                return result;
            }
        }

        /*
         PartIII: bf16 piece-wise non-linear
        */

        /*
        piece-wise non-linear for exp(x)
        */
        bfloat16_t
            exp_proc(bfloat16_t input, float32_t* p_breaks, float32_t* p_slopes, float32_t* p_intercepts)
        {
            int32_t x_int;
            float32_t x_frac;
            float32_t x_in = bf16_to_f32(input);

            /*inf and nan proc*/
            {
                uint32_t value = input.v;
                uint32_t exp = (value >> 7) & 0xff;
                uint32_t mant = value & 0x7f;
                uint32_t sign = (value >> 15) & 1;
                if (exp == 0xff)
                {
                    //nan
                    if (mant != 0)
                    {
                        return input;
                    }
                    else if (sign == 0) //+inf
                    {
                        return input;
                    }
                    else //-inf
                    {
                        bfloat16_t result;
                        result.v = 0;
                        return result;
                    }
                }
            }

            //printf("input is : %f\n", x_in);
            //preproc
            f16_exp_preproc(x_in, &x_int, &x_frac);

            //pwnl
            float32_t result = pwnl_calc(x_frac, p_breaks, p_slopes, p_intercepts);

            //post proc
            f32_u32i_t exp2_f32_u32i;
            exp2_f32_u32i.f = (pow(2, x_int));
            result = f32_mul(result, exp2_f32_u32i.v);

            //printf("output is : %f\n", result);
            bfloat16_t bfResult = f32_to_bf16(result);
            return bfResult;
        }
        /*
        pwnl reciprocal reciprocal preproc: get mantissa and exp
        */
        void
            bf16_recip_rsqrt_preproc(int32_t exp, uint32_t mant, int32_t* p_exp, float32_t* p_frac)
        {
            uint32_t result_mant = 0;

            //get exponent
            exp = exp - 127;

            //normal value
            if (exp != -127)
            {
                result_mant = mant | 0x80;
            }
            else
            {
                //get sub-normal fraction
                int32_t clz_cnt = clz((uint16_t)mant) - 9; // 9=16-7, mantissa only 7 bits
                result_mant = mant << (clz_cnt + 1);
                exp = exp - clz_cnt;
            }
            f32_u32i_t y_frac_f32_u32i;

            y_frac_f32_u32i.f = result_mant * pow(2, -7);
            *p_exp = exp;
            *p_frac = y_frac_f32_u32i.v;

        }

        /*
        piece-wise non-linear for reciprocal(x)
        */
        bfloat16_t
            recip_proc(bfloat16_t input, float32_t* p_breaks, float32_t* p_slopes, float32_t* p_intercepts)
        {
            int32_t x_int;
            uint32_t value = input.v;
            int32_t exp = (value >> 7) & 0xff;
            uint32_t mant = value & 0x7f;
            uint32_t sign = (value >> 15) & 1;
            float32_t x_frac;

            /*zero inf and nan proc*/
            {
                if (exp == 0xff)
                {
                    //nan
                    if (mant != 0)
                    {
                        return input;
                    }
                    else //inf
                    {
                        bfloat16_t result;
                        result.v = 0;
                        return result;
                    }
                }
                else if (exp == 0 && mant == 0) //div(0)
                {
                    bfloat16_t result;
                    result.v = (sign << 15) | 0x7f80;
                    return result;
                }
            }

            //preproc
            bf16_recip_rsqrt_preproc(exp, mant, &x_int, &x_frac);

            //none zero branch
            {
                //pwnl
                float32_t result = pwnl_calc(x_frac, p_breaks, p_slopes, p_intercepts);
                //post proc
                f32_u32i_t recip_xint;
                recip_xint.f = ((1 - 2 * (int32_t)sign) * pow(2, -x_int));
                result = f32_mul(result, recip_xint.v);
                bfloat16_t bfResult = f32_to_bf16(result);
                return bfResult;
            }
        }

        /*
        piece-wise non-linear for rsqrt(x)
        */
        bfloat16_t
            rsqrt_proc(bfloat16_t input, float32_t* p_breaks, float32_t* p_slopes, float32_t* p_intercepts)
        {
            int32_t x_exp;
            float32_t x_frac;
            uint32_t value = input.v;
            int32_t exp = (value >> 7) & 0xff;
            uint32_t mant = value & 0x7f;
            uint32_t sign = (value >> 15) & 1;

            /*zero and nan proc*/
            {

                if (exp == 0xff)
                {
                    //nan
                    if (mant != 0)
                    {
                        return input;
                    }
                    else //inf
                    {
                        bfloat16_t result;
                        result.v = 0;
                        return result;
                    }
                }
                else if (exp == 0 && mant == 0) //div(0),what if 0/0?
                {
                    bfloat16_t result;
                    result.v = 0x7f80;
                    return result;
                }
            }
            //preproc
            bf16_recip_rsqrt_preproc(exp, mant, &x_exp, &x_frac);
            //none zero branch
            {
                //pwnl
                float32_t result = pwnl_calc(x_frac, p_breaks, p_slopes, p_intercepts);
                int result_exp = x_exp;
                //post proc
                if ((x_exp & 1) == 1)
                {
                    result_exp -= 1;
                }
                result_exp >>= 1;
                f32_u32i_t rsqrt_xint;
                rsqrt_xint.f = pow(2, -result_exp);
                if ((x_exp & 1) == 1)
                {
                    float sqrt2 = 0.70710678118654752440084436210485;
                    rsqrt_xint.f *= sqrt2;
                }
                result = f32_mul(result, rsqrt_xint.v);
                bfloat16_t bfResult = f32_to_bf16(result);
                return bfResult;
            }
        }
        /*
        pwnl ln preproc: get mantissa and exp
        */
        void
            bf16_ln_preproc(int32_t exp, uint32_t mant, int32_t* p_exp, float32_t* p_frac)
        {
            uint32_t result_mant = 0;

            //get exponent
            exp = exp - 127;

            //normal value
            if (exp != -127)
            {
                result_mant = mant | 0x80;
            }
            else
            {
                //get sub-normal fraction
                int32_t clz_cnt = clz((uint16_t)mant) - 9; // 9=16-7, mantissa only 7 bits
                result_mant = mant << (clz_cnt + 1);
                exp = exp - clz_cnt;
            }

            f32_u32i_t y_frac_f32_u32i;
            float32_t point25;
            point25.v = 0x3E800000;

            y_frac_f32_u32i.f = result_mant * pow(2, -7);
            *p_exp = exp;
            *p_frac = y_frac_f32_u32i.v;

            // scale to [0.25,0.5)
            *p_exp = exp + 2;
            *p_frac = f32_mul(y_frac_f32_u32i.v, point25);
        }
        /*
        piece-wise non-linear for ln(x)
        */
        bfloat16_t
            ln_proc(bfloat16_t input, float32_t* p_breaks, float32_t* p_slopes, float32_t* p_intercepts)
        {
            int32_t x_exp;
            float32_t x_frac;
            uint32_t value = input.v;
            int32_t exp = (value >> 7) & 0xff;
            uint32_t mant = value & 0x7f;
            uint32_t sign = (value >> 15) & 1;

            /*zero and nan proc*/
            {

                if (sign == 1) //negative value, return error:nan
                {
                    bfloat16_t result;
                    result.v = 0x7fc0;
                    return result;
                }
                else if (exp == 0xff)
                {
                    //nan
                    if (mant != 0)
                    {
                        return input;
                    }
                    else //inf ln(inf) = inf
                    {
                        bfloat16_t result;
                        result.v = 0x7f80;
                        return result;
                    }
                }
                else if (exp == 0 && mant == 0) //ln(x->0) = -inf
                {
                    bfloat16_t result;
                    result.v = 0xff80;
                    return result;
                }

            }
            //preproc
            bf16_ln_preproc(exp, mant, &x_exp, &x_frac);
            //none zero branch
            {
                //pwnl
                float32_t result = pwnl_calc(x_frac, p_breaks, p_slopes, p_intercepts);
                //post proc
                f32_u32i_t ln_temp;
                float ln2 = 0.69314718055994530941723212145818;
                ln_temp.f = (x_exp * ln2);
                result = f32_add(result, ln_temp.v);
                bfloat16_t bfResult = f32_to_bf16(result);
                return bfResult;
            }
        }
        /*
         float16 piece-wise non-linear for exp, reciprocal, rsqrt ,ln...
        */
        float16_t
            Vpwnl::pwnl(float16_t input, float32_t* parament, int idx)
        {
            float32_t slopes[16];
            float32_t intercepts[16];
            for (uint32_t i = 0; i < 16; i++)
            {
                slopes[i] = parament[i];
                intercepts[i] = parament[i + 16];
            }
            switch (idx)
            {
            case PWNL_EXP:

                return exp_proc(input, (float32_t*)f32_exp_breaks, (float32_t*)slopes, (float32_t*)intercepts);
                break;
            case PWNL_RECIP:
                return recip_proc(input, (float32_t*)f32_recip_breaks, (float32_t*)slopes, (float32_t*)intercepts);
                break;
            case PWNL_RSQRT:
                return rsqrt_proc(input, (float32_t*)f32_rsqrt_breaks, (float32_t*)slopes, (float32_t*)intercepts);
                break;
            case PWNL_LN:
                return ln_proc(input, (float32_t*)f32_ln_breaks, (float32_t*)slopes, (float32_t*)intercepts);
                break;
            default:
                return exp_proc(input, (float32_t*)f32_exp_breaks, (float32_t*)slopes, (float32_t*)intercepts);
                break;
            }
        }
        /*
         bfloat16 piece-wise non-linear for exp, reciprocal, rsqrt, ln...
        */
        bfloat16_t
            Vpwnl::pwnl(bfloat16_t input, float32_t* parament, int idx)
        {
            float32_t* slopes;
            float32_t* intercepts;
            for (uint32_t i = 0; i < 16; i++)
            {
                slopes[i] = parament[i];
                intercepts[i] = parament[i + 16];
            }
            switch (idx)
            {
            case PWNL_EXP:
                return exp_proc(input, (float32_t*)f32_exp_breaks, (float32_t*)slopes, (float32_t*)intercepts);
                break;
            case PWNL_RECIP:
                return recip_proc(input, (float32_t*)f32_recip_breaks, (float32_t*)slopes, (float32_t*)intercepts);
                break;
            case PWNL_RSQRT:
                return rsqrt_proc(input, (float32_t*)f32_rsqrt_breaks, (float32_t*)slopes, (float32_t*)intercepts);
                break;
            case PWNL_LN:
                return ln_proc(input, (float32_t*)f32_ln_breaks, (float32_t*)slopes, (float32_t*)intercepts);
                break;
            default:
                return exp_proc(input, (float32_t*)f32_exp_breaks, (float32_t*)slopes, (float32_t*)intercepts);
                break;
            }
        }
        /*
         float32 piece-wise non-linear for exp, reciprocal, rsqrt, ln...
        */
        float32_t
            Vpwnl::pwnl(float32_t input, float32_t* parament, int idx)
        {
            float32_t* slopes;
            float32_t* intercepts;
            for (uint32_t i = 0; i < 16; i++)
            {
                slopes[i] = parament[i];
                intercepts[i] = parament[i + 16];
            }
            switch (idx)
            {
            case PWNL_EXP:
                return exp_proc(input, (float32_t*)f32_exp_breaks, (float32_t*)slopes, (float32_t*)intercepts);
                break;
            case PWNL_RECIP:
                return recip_proc(input, (float32_t*)f32_recip_breaks, (float32_t*)slopes, (float32_t*)intercepts);
                break;
            case PWNL_RSQRT:
                return rsqrt_proc(input, (float32_t*)f32_rsqrt_breaks, (float32_t*)slopes, (float32_t*)intercepts);
                break;
            case PWNL_LN:
                return ln_proc(input, (float32_t*)f32_ln_breaks, (float32_t*)slopes, (float32_t*)intercepts);
                break;
            default:
                return exp_proc(input, (float32_t*)f32_exp_breaks, (float32_t*)slopes, (float32_t*)intercepts);
                break;
            }
        }
    }
}