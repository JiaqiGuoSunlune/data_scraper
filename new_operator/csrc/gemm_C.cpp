#include "gemm_C.h"

void data_setup(int data_type, uint16_t *act_in, uint16_t *wt_in, uint16_t *err_info)
{
    if (data_type == FLOAT16)
    {
        for (int i = 0; i < 32; i++)
        {
            act_in[i] = 0x4285; // 3.25
            wt_in[i] = 0xB509;  // -0.35
        }
    }
    else
    {
        for (int i = 0; i < 32; i++)
        {
            act_in[i] = 0;
            wt_in[i] = 0;
        }
    }
    for(int i = 0; i < 32; i++)
    {
        err_info[i] = 0;
    }
}

uint32_t fp16_2_fp32(uint16_t f16)
{
    uint32_t f16_s = f16 >> 15;
    //printf("f16_s = %X\n", f16_s);
    uint32_t f16_e = (f16 & 0x7FFF) >> 10;
    //printf("f16_e = %X\n", f16_e);
    uint32_t f16_m = f16 & 0x03FF;
    //printf("f16_m = %X\n", f16_m);
    if (f16_e == 0x1F)
    {
        uint32_t output = (f16_s << 31) | (0xFF << 23) | f16_m;
        return output;
    }
    if (f16_e == 0)
    {
        if (f16_m == 0)
        {
            return (f16_s << 31);
        }
        int loge = log2(f16_m);
        uint32_t f32_m = (f16_m & ((1 << loge) - 1)) << (23 - loge);
        uint32_t f32_e = 1 - F16BIAS - (10 - loge) + F32BIAS;
        uint32_t output = (f16_s << 31) | (f32_e << 23) | f32_m;
        return output;
    }
    else
    {
        uint32_t f32_m = f16_m << (23 - 10);
        uint32_t f32_e = f16_e - F16BIAS + F32BIAS;
        uint32_t output = (f16_s << 31) | (f32_e << 23) | f32_m;
        return output;
    }
}

// f16: 1_5_10
void unpack_f16(uint16_t f16_in, int *mantissa, int *exp_out)
{
    uint16_t f16_sign_shift = 15;
    uint16_t f16_e_mask = 0x7FFF;
    uint16_t f16_m_comp = 1 << 10;
    uint16_t f16_e_shift = 10;
    ;
    uint16_t f16_m_mask = 0x03FF;
    uint16_t exp_bias = F16BIAS;
    uint16_t f16_s = f16_in >> f16_sign_shift;
    uint16_t f16_e = (f16_in & f16_e_mask) >> f16_e_shift;
    uint16_t f16_m = f16_in & f16_m_mask;
    int f16_sign_m;
    if (f16_e == 0)
    {
        f16_e = 1;
    }
    else
    {
        f16_m = f16_m | f16_m_comp;
    }
    if (f16_s == 0)
    {
        f16_sign_m = f16_m;
    }
    else
    {
        f16_sign_m = 0 - f16_m;
    }
    *mantissa = f16_sign_m;
    *exp_out = f16_e - F16BIAS;
}

// bf16: 1_8_7
void unpack_bf16(uint16_t f16_in, int *mantissa, int *exp_out)
{
    uint16_t f16_sign_shift = 15;
    uint16_t f16_e_mask = 0x7FFF;
    uint16_t f16_m_comp = 1 << 7;
    uint16_t f16_e_shift = 7;
    ;
    uint16_t f16_m_mask = 0x007F;
    uint16_t exp_bias = BF16BIAS;
    uint16_t f16_s = f16_in >> f16_sign_shift;
    uint16_t f16_e = (f16_in & f16_e_mask) >> f16_e_shift;
    uint16_t f16_m = f16_in & f16_m_mask;
    int f16_sign_m;
    if (f16_e == 0)
    {
        f16_e = 1;
    }
    else
    {
        f16_m = f16_m | f16_m_comp;
    }
    if (f16_s == 0)
    {
        f16_sign_m = f16_m;
    }
    else
    {
        f16_sign_m = 0 - f16_m;
    }
    *mantissa = f16_sign_m;
    *exp_out = f16_e - BF16BIAS;
}

// f8_e4m3: 1_4_3
void unpack_f8(uint8_t f16_in, int *mantissa, int *exp_out)
{
    uint16_t f16_sign_shift = 15;
    uint16_t f16_e_mask = 0x7FFF;
    uint16_t f16_m_comp = 1 << 7;
    uint16_t f16_e_shift = 7;
    ;
    uint16_t f16_m_mask = 0x007F;
    uint16_t exp_bias = BF16BIAS;
    uint16_t f16_s = f16_in >> f16_sign_shift;
    uint16_t f16_e = (f16_in & f16_e_mask) >> f16_e_shift;
    uint16_t f16_m = f16_in & f16_m_mask;
    int f16_sign_m;
    if (f16_e == 0)
    {
        f16_e = 1;
    }
    else
    {
        f16_m = f16_m | f16_m_comp;
    }
    if (f16_s == 0)
    {
        f16_sign_m = f16_m;
    }
    else
    {
        f16_sign_m = 0 - f16_m;
    }
    *mantissa = f16_sign_m;
    *exp_out = f16_e - F16BIAS;
}

float fp32_rm(int data_num, uint16_t *f16_d0, uint16_t *f16_d1, uint16_t fl6_accu)
{
    uint32_t rslt_tmp = fp16_2_fp32(fl6_accu);
    float rslt = *(float *)(&rslt_tmp);
    for (int i = 0; i < data_num; i++)
    {
        uint32_t f32_d0 = fp16_2_fp32(f16_d0[i]);
        uint32_t f32_d1 = fp16_2_fp32(f16_d1[i]);
        float f0 = *(float *)(&f32_d0);
        float f1 = *(float *)(&f32_d1);
        rslt = rslt + f0 * f1;
    }
    return rslt;
}

void fused_multiply(int data_type, uint16_t f16_d0, uint16_t f16_d1, int *mantissa_out, int *exp_out, uint16_t *err_info)
{
//    printf("\n in func fused_multiply\n");
    int f16_e0, f16_e1;
    int f16_m0, f16_m1;
    if (data_type == FLOAT16)
    {
        unpack_f16(f16_d0, &f16_m0, &f16_e0);
        unpack_f16(f16_d1, &f16_m1, &f16_e1);
        if(f16_e0 == 31)
        {
            *err_info = f16_d0;
            return;
        }
        if(f16_e1 == 31)
        {
            *err_info = f16_d1;
            return;
        }
    }
    else if (data_type == BFLOAT16)
    {
        unpack_bf16(f16_d0, &f16_m0, &f16_e0);
        unpack_bf16(f16_d1, &f16_m1, &f16_e1);
        if(f16_e0 == 255)
        {
            *err_info = f16_d0;
            return;
        }
        if(f16_e1 == 255)
        {
            *err_info = f16_d1;
            return;
        }
    }
    else if (data_type == FLOAT8E4M3)
    {
        printf("f8 unpack function not ready!\n");
    }

    *mantissa_out = f16_m0 * f16_m1;
    // max bit counts: f16_m0 has 10+1+1 bits, two multiply needs 12*2-1 = 23bits
    // if bf16 needs less than fp16, not to mention fp8
    *exp_out = f16_e0 + f16_e1;
//    printf("f16_e0, f16_e1 = %X; %X\n", f16_e0, f16_e1);
//    printf("f16_m0, f16_m1 = %X; %X\n", f16_m0, f16_m1);
//    printf("f16_sign_m0, f16_sign_m1 = %X; %X\n", f16_m0, f16_m1);
//    printf("f16_sign_m0, f16_sign_m1 = %d; %d\n", f16_m0, f16_m1);
//    printf("mantissa_out = %X; exp_out = %x;\n\n", *mantissa_out, *exp_out);
}

uint16_t fused_accumulate(int data_type, int data_num, int csa_bw, int *mantissa_in, int *exp_in, uint16_t *err_info, uint16_t accu_data)
{
//    printf("\n###########in func fused_accumulate###########\n");
    for(int i = 0; i<32; i++)
    {
        if(err_info[i]!=0)
        {
            return err_info[i];
        }
    }
    int accu_mantissa, accu_exp;
    int full_bw;
    int elem_vld_bits;
    int sign, exp, mantissa;
    int sign_move_bits;
    int rslt_exp_bias;
    if (data_type == FLOAT16)
    {
        unpack_f16(accu_data, &accu_mantissa, &accu_exp);
        full_bw = 23;
        elem_vld_bits = 10;
        sign_move_bits = 15;
        rslt_exp_bias = F16BIAS;
        // for fp16, the multiplied mantissa point behind bit[20]
        // so for pre-multiplied fp16 accumulated data, the mantissa point behind bit[10]
    }
    else if (data_type == BFLOAT16)
    {
        unpack_bf16(accu_data, &accu_mantissa, &accu_exp);
        full_bw = 17;
        elem_vld_bits = 7;
        sign_move_bits = 15;
        rslt_exp_bias = BF16BIAS;
        // for fp16, the multiplied mantissa point behind bit[14]
        // so for pre-multiplied bf16 accumulated data, the mantissa point behind bit[7]
    }
    else if (data_type == FLOAT8E4M3)
    {
        sign_move_bits = 7;
        elem_vld_bits = 3;
        rslt_exp_bias = F8E4M3BIAS;
        printf("f8 function to be done!\n");
    }

//    printf("accu_exp = %d; accu_mantissa = %x\n", (accu_exp + elem_vld_bits), accu_mantissa);
    *(mantissa_in + data_num) = accu_mantissa;
    *(exp_in + data_num) = accu_exp + elem_vld_bits;
    int exp_bias = full_bw - csa_bw;
    int max_exp = 0;
    for (int i = 0; i < data_num + 1; i++)
    {
        if (max_exp < exp_in[i])
        {
            max_exp = exp_in[i];
        }
    }
    max_exp += exp_bias;
    int mantissa_out = 0;
    int mantissa_abs;
    int aligned_mantissa[33];
//    printf("aligned mantissa:\n");
    for (int i = 0; i < data_num + 1; i++)
    {
        int mv_tmp = max_exp - exp_in[i];
        if(mv_tmp > 0)
        {
            aligned_mantissa[i] = mantissa_in[i] >> mv_tmp;
        }
        else
        {
            aligned_mantissa[i] = mantissa_in[i] << (-mv_tmp);
        }
//        printf("%x ", aligned_mantissa[i]);
    }
//    printf("\n");

    for(int i = 0; i < data_num + 1; i++)
    {
        mantissa_out += aligned_mantissa[i];
    }
    if (mantissa_out == 0)
    {
        return 0;
    }
    if (mantissa_out < 0)
    {
        mantissa_abs = -mantissa_out;
        sign = 1 << sign_move_bits;
    }
    else
    {
        mantissa_abs = mantissa_out;
        sign = 0;
    }
    int mantissa_bits = log2(mantissa_abs);
    int mv_bits = mantissa_bits - 2 * elem_vld_bits;
    int exp_tmp = max_exp + mv_bits + rslt_exp_bias;
    int normal_mantissa = 0;
    if (exp_tmp > 0)
    {
        exp = exp_tmp;
        int man_move_bits = mantissa_bits - elem_vld_bits;
        if(man_move_bits > 0)
        {
            normal_mantissa = mantissa_abs >> man_move_bits;
        }
        else
        {
            normal_mantissa = mantissa_abs << (-man_move_bits);
        }
        mantissa = normal_mantissa & ((1 << elem_vld_bits) - 1);
    }
    else if (exp_tmp == 0)
    {
        exp = exp_tmp;
        int mv_tmp = 1 + mantissa_bits - elem_vld_bits;
        if(mv_tmp > 0)
        {
            mantissa = mantissa_abs >> mv_tmp;
        }
        else
        {
            mantissa = mantissa_abs << (-mv_tmp);
        }
    }
    else
    {
        exp = 0;
        int mantissa_final_mv = 1 + mantissa_bits - elem_vld_bits - exp_tmp;
        if(mantissa_final_mv > 0)
        {
            mantissa = mantissa_abs >> mantissa_final_mv;
        }
        else
        {
        mantissa = mantissa_abs << (-mantissa_final_mv);
        }
    }
//    printf("mantissa_abs = %x; mantissa_bits = %d; move_bits = %d; elem_vld_bits = %d\n", mantissa_abs, mantissa_bits, mv_bits, elem_vld_bits);
//    printf("max_exp = %d; exp_tmp = %d\n", max_exp, exp_tmp);
//    printf("normal_mantissa = %x; mantissa = %x\n", normal_mantissa, mantissa);

    return (sign | (exp << elem_vld_bits) | mantissa);
}

int main()
{
    uint16_t act_in[32];
    uint16_t wt_in[32];
    uint16_t accu_in = 0x4715;
    uint32_t tmp;
    int mantissa[33];
    int exp[33];
    uint16_t err_info[32];
#if 0
    printf("hello, world!\n");
    tmp = fp16_2_fp32(accu_in);
    float f_tmp = *(float *)(&tmp);
    printf("test case: fp16-0x4500 = %f\n", *(float *)(&tmp));
    printf("tmp = %X\n", tmp);
    uint32_t test = 0b0;
    uint32_t log = log2(test);
    printf("log = %d\n", log);
#endif

#if 1
    int data_num = 8;
    int csa_vld_bits = 25;
    data_setup(FLOAT16, act_in, wt_in, err_info);
    for (int i = 0; i < data_num; i++)
    {
        fused_multiply(FLOAT16, act_in[i], wt_in[i], (mantissa + i), (exp + i), (err_info + i));
    }
    uint16_t rslt = fused_accumulate(FLOAT16, data_num, csa_vld_bits, mantissa, exp, err_info, accu_in);
    uint32_t fp_rslt = fp16_2_fp32(rslt);
    printf("float rslt = %f\n", *(float *)&fp_rslt);
    printf("int rslt = %x\n", rslt);
    float rm_rslt = fp32_rm(data_num, act_in, wt_in, accu_in);
    printf("fp32_rm rslt = %f\n", rm_rslt);
#endif
    return 0;
}