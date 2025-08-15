#include "gemm_C.h"

uint32_t fp16_2_fp32(uint16_t f16)
{
    uint32_t f16_s = f16 >> 15;
    //printf("f16_s = %X\n", f16_s);
    uint32_t f16_e = (f16 & 0x7FFF) >> 10;
    //printf("f16_e = %X\n", f16_e);
    uint32_t f16_m = f16 & 0x03FF;
    //printf("f16_m = %X\n", f16_m);
    if (f16_e == 0x1F){
        uint32_t output = (f16_s << 31) | (0xFF << 23) | f16_m;
        return output;
    }
    if (f16_e == 0){
        if (f16_m == 0){
            return (f16_s << 31);
        }
        int loge = log2(f16_m);
        uint32_t f32_m = (f16_m & ((1 << loge) - 1)) << (23 - loge);
        uint32_t f32_e = 1 - FP16BIAS - (10 - loge) + FP32BIAS;
        uint32_t output = (f16_s << 31) | (f32_e << 23) | f32_m;
        return output;
    }else{
        uint32_t f32_m = f16_m << (23 - 10);
        uint32_t f32_e = f16_e - FP16BIAS + FP32BIAS;
        uint32_t output = (f16_s << 31) | (f32_e << 23) | f32_m;
        return output;
    }
}

int read_data_from_file(const char *filename, uint16_t *array, int n, int start_pos) {
    FILE *file = fopen(filename, "r");
    if (file == NULL) {
        perror("Error opening file");
        return -1; // 返回错误代码
    }

    int number;
    for(int i = 0; i < start_pos; i++){
        int brk = fscanf(file, "%x", &number);
        if(brk == 0){
            break;
        }
    }
    for(int i = 0; i < n; i++){
        int brk = fscanf(file, "%x", &number);
        if(brk == 0){
            break;
        }
        array[i] = number;
    }
    
    fclose(file); // 关闭文件
    return 0; // 返回实际读取的整数数量
}

void data_setup(int data_type, uint16_t *act_in, uint16_t *wt_in, uint16_t *acc_in)
{
    if (data_type == 0){
        for (int i = 0; i < 32; i++){
            act_in[i] = 0x4285; // 3.25
            wt_in[i] = 0xB509;  // -0.35
        }
    }else{
        for (int i = 0; i < 32; i++){
            act_in[i] = 0;
            wt_in[i] = 0;
        }
    }
    *acc_in = 0x4580; // 5.5
}
float fp32_tensor_rm(int data_num, int data_type, uint16_t *f16_d0, uint16_t *f16_d1, int acc_in_flag, uint16_t f16_acc, int print_en)
{
    uint32_t rslt_tmp = acc_in_flag == 1 ? (data_type == 0 ? fp16_2_fp32(f16_acc) : (f16_acc << 16)) : 0;
    float rslt = *(float *)(&rslt_tmp);
    for (int i = 0; i < data_num; i++){
        uint32_t f32_d0 = data_type == 0 ? fp16_2_fp32(f16_d0[i]) : f16_d0[i] << 16;
        uint32_t f32_d1 = data_type == 0 ? fp16_2_fp32(f16_d1[i]) : f16_d1[i] << 16;
        float f0 = *(float *)(&f32_d0);
        float f1 = *(float *)(&f32_d1);
        if(print_en == 1){
            if(i == 0){
                printf("acc_data = %x(%f);\n", rslt_tmp, rslt);
            }
            printf("act_data = %x(%f); wt_data = %x(%f);\n", f16_d0[i], f0, f16_d1[i], f1);
        }
        rslt = rslt + f0 * f1;
    }
    return rslt;
}

float fp32_tensor_deq_rm(int data_num, int data_type, int deq_type, uint16_t *f16_d0, uint8_t *f16_d1_int, uint16_t *f16_d1_s, uint16_t *f16_d1_z, int acc_in_flag, uint16_t f16_acc, int print_en)
{
    uint32_t rslt_tmp = acc_in_flag == 1 ? (data_type == 0 ? fp16_2_fp32(f16_acc) : (f16_acc << 16)) : 0;
    float rslt = *(float *)(&rslt_tmp);
    for (int i = 0; i < data_num; i++){
        uint32_t f32_d1_s = data_type == 0 ? fp16_2_fp32(f16_d1_s[i]) : f16_d1_s[i] << 16;
        uint32_t f32_d1_z = data_type == 0 ? fp16_2_fp32(f16_d1_z[i]) : f16_d1_z[i] << 16;
        int wt_int;// deq_type: 0: f16; 1:f8; 2:u8; 4:u4; 8:s8; 16:s4;
        if(deq_type == 8){
            wt_int = (f16_d1_int[i] << 24) >> 24;
        }else if(deq_type == 16){
            wt_int = (f16_d1_int[i] << 28) >> 28;
        }else{
            wt_int = f16_d1_int[i];
        }
        float f_wt_int = *(float *)&wt_int;
        float f1_s = *(float *)&f32_d1_s;
        float f1_z = *(float *)&f32_d1_z;
        float f1 = f1_s * f_wt_int + f1_z;

        uint32_t f32_d0 = data_type == 0 ? fp16_2_fp32(f16_d0[i]) : f16_d0[i] << 16;
        float f0 = *(float *)(&f32_d0);
        if(print_en == 1){
            if(i == 0){
                printf("acc_data = %x(%f);\n", rslt_tmp, rslt);
            }
            printf("act_data = %x(%f);\n", f16_d0[i], f0);
        }
        rslt = rslt + f0 * f1;
    }
    return rslt;
}

float fp32_dot_element_rm(int data_type, uint16_t f16_d0, uint16_t f16_d1, uint16_t f16_d2, int print_en)
{

    uint32_t f32_d0 = data_type == 0 ? fp16_2_fp32(f16_d0) : f16_d0 << 16;
    uint32_t f32_d1 = data_type == 0 ? fp16_2_fp32(f16_d1) : f16_d1 << 16;
    uint32_t f32_d2 = data_type == 0 ? fp16_2_fp32(f16_d2) : f16_d2 << 16;
    float f0 = *(float *)(&f32_d0);
    float f1 = *(float *)(&f32_d1);
    float f2 = *(float *)(&f32_d2);
    if(print_en == 1){
        printf("f0 = %x(%f); f1 = %x(%f); f2 = %x(%f);\n", f16_d0, f0, f16_d1, f1, f16_d2, f2);
    }
    float rslt = f0 * f1 + f2;
    return rslt;
}



// f16: 1_5_10
void unpack_f16(uint16_t fp_in, int data_type, int *err_out, int *exp_out, int *man_comp_out)
{
    int f16_sign = fp_in >> 15;
    int f16_exp;
    int f16_man_ori, f16_man_comp;
    int error = 0;
    if(data_type == FLOAT16){ // input data type is fp16
        f16_exp = (fp_in & 0x7FFF) >> 10;
        f16_man_ori = fp_in & 0x3FF;
        if(f16_exp == 0){
            f16_exp = 1;
        }else{
            f16_man_ori = (1 << 10) | f16_man_ori;
        }
        if(f16_exp == 0x1F){
            error = 1;
        }
    }
    if(data_type == BFLOAT16){ // input data type is bf16
        f16_exp = (fp_in & 0x7FFF) >> 7;
        f16_man_ori = fp_in & 0x7F;
        if(f16_exp == 0){
            f16_exp = 1;
        }else{
            f16_man_ori = (1 << 7) | f16_man_ori;
        }
        if(f16_exp == 0xFF){
            error = 1;
        }
    }
    if(f16_sign == 1){
        f16_man_comp = -f16_man_ori;
    }else{
        f16_man_comp = f16_man_ori;
    }
    *err_out = error;
    *exp_out = f16_exp;
    *man_comp_out = f16_man_comp;
}

void tc_rtl_unpack(uint16_t fp_in, int data_type, int *prep_rslt, int *err_out)
    // for fp16(1-5-10) and bf16(1-8-7); output s-e-m: [19]-[18:11]-[10:0]
    // for fp8_e4m3; output s0-e0-m0-s1-e1-m1;[19]-[18:15]-[14:11]-[10]-[9:6]-[5:2]-[1:0]([1:0] always 00)
{
    int f16_exp;
    int f16_man;
    int f16_sign;
    int error;

    if(data_type == FLOAT16){ // input data type is fp16
        f16_exp = (fp_in & 0x7FFF) >> 10;
        f16_man = fp_in & 0x3FF;
        if(f16_exp == 0){
            f16_exp = 1;
        }else{
            f16_man = (1 << 10) | f16_man;
        }
        if(f16_exp == 0x1F){
            error = 1;
        }else{
            error = 0;
        }
        f16_sign = fp_in >> 15;
        *prep_rslt = (f16_sign << 19) | (f16_exp << 11) | f16_man;
        *err_out = *err_out | error;
        return;
    }
    if(data_type == BFLOAT16){ // input data type is bf16
        f16_exp = (fp_in & 0x7FFF) >> 7;
        f16_man = fp_in & 0x7F;
        if(f16_exp == 0){
            f16_exp = 1;
        }else{
            f16_man = (1 << 7) | f16_man;
        }
        if(f16_exp == 0xFF){
            error = 1;
        }else{
            error = 0;
        }
        f16_sign = fp_in >> 15;
        *prep_rslt = (f16_sign << 19) | (f16_exp << 11) | (f16_man << 3);
        *err_out = error;
        return;
    }
    int f8_s0, f8_s1;
    int f8_e0, f8_e1;
    int f8_m0, f8_m1;
    if(data_type == FLOAT8E4M3){ // input data type is fp8_e4m3
        f8_s0 = fp_in >> 15;
        f8_s1 = (fp_in & 0x80) >> 7;
        f8_e0 = (fp_in & 0x7FFF) >> 11; 
        f8_e1 = (fp_in & 0x7F) >> 3;
        f8_m0 = (fp_in & 0x700) >> 8;
        f8_m1 = fp_in & 0x7;

        if(f8_e0 == 0){
            f8_e0 = 1;
        }else{
            f8_m0 = f8_m0 | (1 << 3);
        }
        if(f8_e1 == 0){
            f8_e1 = 1;
        }else{
            f8_m1 = f8_m1 | (1 << 3);
        }
        if(f8_e0 == 0xF || f8_e1 == 0xF){
            error = 1;
        }else{
            error = 0;
        }
        *prep_rslt = (f8_s0 << 19) | (f8_e0 << 15) | (f8_m0 << 11) | (f8_s1 << 10) | (f8_e1 << 6) | (f8_m1 << 2);
        *err_out = error;
        return;
    }
}



void tc_rtl_multiply(int data_type, int *prep_data_act, int *prep_data_wt,
                    int *err_out, int *sign_out0, int *sign_out1, int *exp_out0, int *exp_out1, int *man_out0, int *man_out1)
{
    // for fp16(1-5-10) and bf16(1-8-7); output s-e-m: [19]-[18:11]-[10:0]
    // for fp8_e4m3; output s0-e0-m0-s1-e1-m1;[19]-[18:15]-[14:11]-[10]-[9:6]-[5:2]-[1:0]([1:0] always 00)
    // printf("\nin func fused_multiply:\n");
    // mul0: f16 mul and f8 mul high part;
    int mul0_s0[32], mul0_s1[32], mul0_sign[32];
    int mul0_e0[32], mul0_e1[32], mul0_exp[32];
    int mul0_m0[32], mul0_m1[32], mul0_man[32];
    int mul_err = 0;
    for(int i = 0; i < 32; i++){
        mul0_s0[i] = prep_data_act[i] >> 19;
        mul0_s1[i] = prep_data_wt[i] >> 19;
        
        if(data_type == FLOAT8E4M3){
            mul0_e0[i] = (prep_data_act[i] & 0x7FFFF) >> 15; 
            mul0_e1[i] = (prep_data_wt[i] & 0x7FFFF) >> 15;
        }else{
            mul0_e0[i] = (prep_data_act[i] & 0x7FFFF) >> 11; 
            mul0_e1[i] = (prep_data_wt[i] & 0x7FFFF) >> 11;
        }
        
        if(data_type == FLOAT8E4M3){
            mul0_m0[i] = ((prep_data_act[i] & 0x7FFF) >> 11) << 4;
            mul0_m1[i] = ((prep_data_wt[i] & 0x7FFF) >> 11) << 4;
        }else{
            mul0_m0[i] = (prep_data_act[i] >> 3) & 0xFF;
            mul0_m1[i] = (prep_data_wt[i]  >> 3) & 0xFF;
        }

        mul0_sign[i] = mul0_s0[i] == mul0_s1[i];
        if(data_type == BFLOAT16){
            mul0_exp[i] = mul0_e0[i] + mul0_e1[i] - BF16BIAS;
            mul0_exp[i] = mul0_exp[i] < 0 ? 0 : mul0_exp[i];
            mul_err     = mul0_exp[i] >= 256? 1 : mul_err;
        }else{
            mul0_exp[i] = mul0_e0[i] + mul0_e1[i];
        }
        mul0_man[i] = mul0_m0[i] * mul0_m1[i];
    }
    // for fp8_e4m3; output s0-e0-m0-s1-e1-m1;[19]-[18:15]-[14:11]-[10]-[9:6]-[5:2]-[1:0]([1:0] always 00)
    int mul1_s0[32], mul1_s1[32], mul1_sign[32];
    int mul1_e0[32], mul1_e1[32], mul1_exp[32];
    int mul1_m0[32], mul1_m1[32], mul1_man[32];
    for(int i = 0; i < 32; i++){
        if(data_type == FLOAT8E4M3){
            mul1_s0[i] = (prep_data_act[i] & 0x7FF) >> 10;
            mul1_s1[i] = (prep_data_wt[i]  & 0x7FF) >> 10;
            
            mul1_e0[i] = (prep_data_act[i] & 0x3FF) >> 6; 
            mul1_e1[i] = (prep_data_wt[i] & 0x3FF) >> 6;

            mul1_m0[i] = (prep_data_act[i] & 0x3F) >> 2;
            mul1_m1[i] = (prep_data_wt[i]  & 0x3F) >> 2;
        }
        else{
            mul1_s0[i] = 0;
            mul1_s1[i] = 0;
            mul1_e0[i] = 0; 
            mul1_e1[i] = 0;
            mul1_m0[i] = 0;
            mul1_m1[i] = 0;
        }
        mul1_sign[i] = mul1_s0[i] == mul1_s1[i];
        mul1_exp[i] = mul1_e0[i] + mul1_e1[i];
        mul1_man[i] = mul1_m0[i] * mul1_m1[i];
    }

    for(int i = 0; i < 32; i++){
        *err_out        = mul_err;
        *(sign_out0+ i) = mul0_sign[i];
        *(sign_out1+ i) = mul1_sign[i];
        *(exp_out0 + i) = mul0_exp[i];
        *(exp_out1 + i) = mul1_exp[i];
        *(man_out0 + i) = mul0_man[i];
        *(man_out1 + i) = mul1_man[i];
        // printf("err = %1d; s0 = %1d; s1 = %1d; e0 = %2d; e1 = %2d; m0 = %3x; m1 = %3x;\n", mul_err, mul0_sign[i], mul1_sign[i], mul0_exp[i],mul1_exp[i], mul0_man[i], mul1_man[i]);
    }
}

int flb(int full_bw, int data){
    // input data must >= 0
    int data_bw = 0;
    int data_in = data;
    for(int i = 0; i <32; i++){
        if(data == 0){
            data_bw = i;
            break;
        }
        data = data >> 1;
    }
    return full_bw - data_bw; 
}


void tc_rtl_accumulate(int data_type, int round_num, int acc_in_flag,
                        uint16_t acc_din, int *mid_err, int *mid_exp, int *mid_man, int comp_bit,
                        int err_in, int *sign_in0, int *sign_in1, int *exp_in0, int *exp_in1, int *man_in0, int *man_in1)
{
    //find max_exp
    int max_exp = 0;
    for(int i = 0; i < 32; i++){
        if (max_exp < exp_in0[i]){
            max_exp = exp_in0[i];
        }
        if (max_exp < exp_in1[i]){
            max_exp = exp_in1[i];
        }
    }

    // mantissa alignment
    // mul0: s-2-14;    mul1: s-2-6;
    int mv_bit0[32];
    int mv_bit1[32];
    int man_post_mv0[32];
    int man_post_mv1[32];
    int man_post_mv_comp0[32];
    int man_post_mv_comp1[32];
    int man_post_mv_comp1_align[32];
    int man_sum = comp_bit; // s-8-14  sign[31:22]-[21:14]-[13:0]
    int extra_bit = 2; 
    for(int i = 0; i < 32; i++){
        mv_bit0[i] = max_exp - exp_in0[i];
        mv_bit1[i] = max_exp - exp_in1[i];

        man_post_mv0[i] = mv_bit0[i] >= 32 ? 0 : man_in0[i] >> mv_bit0[i];
        man_post_mv1[i] = mv_bit1[i] >= 32 ? 0 : (man_in1[i] << extra_bit) >> mv_bit1[i];

        man_post_mv_comp0[i] = sign_in0[i] == 1 ? man_post_mv0[i] : (-man_post_mv0[i] - 1);
        man_post_mv_comp1[i] = sign_in1[i] == 1 ? man_post_mv1[i] : (-man_post_mv1[i] - 1);

        man_post_mv_comp1_align[i] = man_post_mv_comp1[i] << (8 - extra_bit);

        man_sum = man_sum + man_post_mv_comp0[i] + man_post_mv_comp1_align[i];
        //printf("man_sum = %x; [%d] mvbit_0 = %d; man_mv0 = %x; man_mv1 = %x;\n", man_sum, i, mv_bit0[i], man_post_mv_comp0[i], man_post_mv_comp1_align[i]);
    }
    //printf("csa out before easy norm: max_exp = %d; csa_out = %x\n", max_exp, man_sum);
    // csa out result and easy norm:
    int csa_out_man; // dot after bit[14], we have 14 bit decimal
    int csa_out_exp;
    int norm_man_sum = man_sum >> (22-6);
    if(norm_man_sum == 0xFFFFFFFF | norm_man_sum == 0){
        csa_out_exp = max_exp - 6;
        csa_out_man = man_sum << 6;
    }else{
        csa_out_exp = max_exp;
        csa_out_man = man_sum;
    }
    //printf("csa out after easy norm: max_exp = %d; csa_out = %x\n", csa_out_exp, csa_out_man);

    // acc unpack in and align
    int acc_exp;
    int acc_man_comp;
    int acc_err;
    int data_type_acc = data_type == 2 ? 1 : data_type;
    unpack_f16(acc_din, data_type_acc, &acc_err, &acc_exp, &acc_man_comp);
    if(data_type == 0){
        acc_exp = acc_exp + FP16BIAS;
    }else if(data_type == 2){
        acc_exp = acc_exp - BF16BIAS + FP8BIAS + FP8BIAS;
    }
    acc_man_comp = acc_man_comp << 4;//acc has 10bit decimal; csa out has 14bit decimal, so << 4;

    // mid register;
    if(round_num == 0){
        if(acc_in_flag == 1){
            *mid_man = acc_man_comp;
            *mid_exp = acc_exp;
            *mid_err = acc_err;
        }else{
            *mid_man = 0;
            *mid_exp = 0;
            *mid_err = 0;
        }
    }
    //printf("input mid register: mid_err = %d; mid_exp = %d; mid_man = %x\n", *mid_err, *mid_exp, *mid_man);
    // reg data add with csa out data
    int mix_large_exp;
    int mix_csa_mv_bit, mix_reg_mv_bit;
    int mix_csa_mv_man, mix_reg_mv_man;

    mix_large_exp = *mid_exp > csa_out_exp ? *mid_exp : csa_out_exp;
    mix_csa_mv_bit = mix_large_exp - csa_out_exp;
    mix_reg_mv_bit = mix_large_exp - *mid_exp;
    mix_csa_mv_man = mix_csa_mv_bit >= 32 ? 0 : csa_out_man >> mix_csa_mv_bit;
    mix_reg_mv_man = mix_reg_mv_bit >= 32 ? 0 : *mid_man >> mix_reg_mv_bit;
    //printf("mix_large_exp = %d; csa_mv = %d, mid_mv = %d; csa_man_mv = %x; mid_man_mv = %x\n", mix_large_exp, mix_csa_mv_bit, mix_reg_mv_bit, mix_csa_mv_man, mix_reg_mv_man);

    int mix_exp_rslt;
    int mix_man_rslt;
    mix_exp_rslt = mix_large_exp + 1;
    mix_man_rslt = (mix_csa_mv_man + mix_reg_mv_man + 1) >> 1;

    //printf("mix result: mix_exp = %d; mix_man = %x\n", mix_exp_rslt, mix_man_rslt);

    // find leading bit of mix result
    int mix_man_rslt_ori = mix_man_rslt < 0 ? (-mix_man_rslt - 1) : mix_man_rslt;
    int full_bw = 22; // s-i-d = 1-8-14;
    int flb_bit = flb(22, mix_man_rslt_ori); // TODO: test
    int mix_man_rslt_mv = mix_man_rslt_ori << flb_bit;
    flb_bit = mix_man_rslt_ori == 0 ? 21 : flb_bit;
    int flb_exp_rslt = mix_exp_rslt - flb_bit;
    int flb_man_rslt = mix_man_rslt < 0 ? (-mix_man_rslt_mv -1) : mix_man_rslt_mv;

    //store mid register data
    *mid_err = *mid_err | err_in;
    *mid_exp = flb_exp_rslt;
    *mid_man = flb_man_rslt;
    // printf("mid register output : mid_err = %d; mid_exp = %d; mid_man = %x\n", *mid_err, *mid_exp, *mid_man);
    //printf("### end of accumulate module\n\n");
}


uint16_t tc_rtl_output(int data_type, int mid_err, int mid_exp, int mid_man)
{
    // data_type = 0: fp16 in&out; =1: bf16 in&out; =2: fp8 in bf16 out;
    // out_man: [s]-[int]-[dec] = [1]-[8]-[14] = [22][21:14][14:0]
    int out_bias;
    if(data_type == FLOAT16){
        out_bias = 7 - FP16BIAS;
    }else if(data_type == FLOAT8E4M3){
        out_bias = 7 - FP8BIAS - FP8BIAS + BF16BIAS;
    }else{
        out_bias = 7;
    }
    int out_sign    = mid_man < 0 ? 1 : 0;
    int out_exp_pre = mid_exp + out_bias;
    int out_err;
    int out_mv_bit  = out_exp_pre <= 0 ? 1 - out_exp_pre : 0;
    int out_exp     = out_exp_pre <= 0 ? 0               : out_exp_pre;

    int out_man_ori = mid_man < 0 ? (0 - mid_man - 1) : mid_man;
    int out_man_mv  = out_mv_bit >= 32 ? 0 : out_man_ori >> out_mv_bit;
    // bf16 silent nan = 0 1111-1111 100-0001 = 0111-1111-1100-0001 = 16'h7FC1;
    // fp16 silent nan = 0 1111-1 1000-0000-01= 0111-1110-0000-0001 = 16'h7E01;
    int f16_exp, f16_man;
    int bf16_exp, bf16_man;
    if(data_type == FLOAT16){
        out_err = mid_err | (out_exp >= 0x1F);
        if(out_err > 0){
            return 0x7E01;
        }else{
            f16_exp = out_exp & 0x1F;
            f16_man = (out_man_mv >> 11) & 0x3FF;
            //f16 s-e-m: [15][14:10][9:0]
            // printf("f16exp = %d; out_man_mv = %x; f16man = %x;\n", f16_exp, out_man_mv, f16_man);
            return (out_sign << 15) | (f16_exp << 10) | f16_man;
        }
    }else{
        out_err = mid_err | (out_exp >= 0xFF);
        if(out_err > 0){
            return 0x7FC1;
        }else{
            bf16_exp = out_exp & 0xFF;
            bf16_man = (out_man_mv >> 14) & 0x7F;
            //bf16 s-e-m: [15][14:7][6:0]
            // printf("f16exp = %d; out_man_mv = %x; f16man = %x;\n", bf16_exp, out_man_mv, bf16_man);
            return (out_sign << 15) | (bf16_exp << 7) | bf16_man;
        }
    }
}

float fp_to_float(int data_type, uint16_t din)
{
    int exp;
    int man;
    int sign;
    if(data_type == 0){
        int man_pre = din & 0x3FF;
        int exp_pre = (din >> 10) & 0x1F;
        int sign    = din >> 15;
        if(exp_pre == 0){
            exp = 1;
            man = man_pre;
        }else{
            exp = exp_pre;
            man = man_pre | 0x400;
        }
        float rslt = ((float)man) * pow(2, (exp - 15 - 10));
        rslt = sign > 0 ? (0 - rslt) : rslt;
        if(exp_pre == 0x1F){
            printf("###err alert: %x", din);
        }
        return rslt;
    }else if(data_type == 1){
        int man_pre = din & 0x7F;
        int exp_pre = (din >> 7) & 0xFF;
        int sign    = din >> 15;
        if(exp_pre == 0){
            exp = 1;
            man = man_pre;
        }else{
            exp = exp_pre;
            man = man_pre | 0x80;
        }
        float rslt = ((float)man) * pow(2, (exp - 127 - 7));
        if(exp_pre == 0xFF){
            printf("###err alert: %x", din);
        }
        return rslt;
    }else{
        int man_pre = din & 0x7;
        int exp_pre = (din >> 3) & 0xF;
        int sign    = din >> 7;
        if(exp_pre == 0){
            exp = 1;
            man = man_pre;
        }else{
            exp = exp_pre;
            man = man_pre | 0x8;
        }
        if(din == 0xFF || din == 0x7F){
            printf("###err alert: %x", din);
        }
        float rslt = ((float)man) * pow(2, (exp - 7 - 3));
        rslt = sign > 0 ? (0 - rslt) : rslt;
        return rslt;
    }
}

void rtl_tensor_top(int data_type, int rnd_num, int extra_bit, int acc_in_flag, const char *data_name)
{
    int comp_bit; // todo:
    if(data_type == 0){
        comp_bit = 0;
    }else if(data_type == 1){
        comp_bit = 0;
    }else{
        comp_bit = 0;
    }

    // init input data;
    uint16_t act_in[32*rnd_num];
    uint16_t wt_in[32*rnd_num];
    uint16_t acc_in = 1;


    int count;
    count = read_data_from_file(data_name, act_in, 32*rnd_num, 0);
    count = read_data_from_file(data_name, wt_in, 32*rnd_num, 32);
    count = read_data_from_file(data_name, &acc_in, 1, 1);

    // for(int i = 0; i < 31; i++){
    //     act_in[i] =0;
    //     wt_in[i] = 0;
    // }

    // prep data
    int prep_act[32];
    int prep_wt[32];
    int prep_err = 0;

    // mul data
    int mul_err;
    int mul_sign0[32], mul_sign1[32];
    int mul_exp0[32], mul_exp1[32];
    int mul_man0[32], mul_man1[32];
    
    // mid register data
    int mid_err;
    int mid_exp;
    int mid_man;


    printf("simulate start!\n");
    for(int i = 0; i < rnd_num; i++){
        for(int j = 0; j < 32; j++){
            tc_rtl_unpack(act_in[32*i + j], data_type, (prep_act + j), &prep_err);
            tc_rtl_unpack(wt_in[32*i + j], data_type, (prep_wt + j), &prep_err);
        }
        // printf("prep_act:\n");
        // for(int j = 0; j < 32; j++){
        //     printf("%4x; %6x, %1x, %3x; %4x\n",act_in[j], prep_act[j], prep_act[j] >>19, (prep_act[j] & 0x7FFFF)>>11, prep_act[j] & 0x7FF);
        // }
        // printf("prep_wt:\n");
        // for(int j = 0; j < 32; j++){
        //     printf("%4x; %6x, %1x, %8x; %11x\n",wt_in[j], prep_wt[j], prep_wt[j] >>19, (prep_wt[j] & 0x7FFFF)>>11, prep_wt[j] & 0x7FF);
        // }
        // printf("round %d unpack complete!\n", i);
        tc_rtl_multiply(data_type, prep_act, prep_wt, &mul_err, mul_sign0, mul_sign1, mul_exp0, mul_exp1, mul_man0, mul_man1);
        // printf("round %d multiply complete!\n", i);
        tc_rtl_accumulate(data_type, i, acc_in_flag, acc_in, &mid_err, &mid_exp, &mid_man, comp_bit, mul_err, mul_sign0, mul_sign1, mul_exp0, mul_exp1, mul_man0, mul_man1);
        // printf("round %d accumulate complete!\n", i);
        uint16_t rtl_f16_out = tc_rtl_output(data_type, mid_err, mid_exp, mid_man);

        uint32_t rtl_f32_out = data_type == 0 ? fp16_2_fp32(rtl_f16_out) : (rtl_f16_out << 16);
        float rtl_fp32_rslt = *(float *)&rtl_f32_out;
        // float rm_rslt = fp32_tensor_rm(32*(i+1), data_type, act_in, wt_in, acc_in_flag, acc_in, 0);
        printf("rslt = %x; float rslt = %f;\n", rtl_f16_out, rtl_fp32_rslt);
    }
    float rm_rslt = acc_in_flag > 0 ? (fp_to_float(data_type, acc_in)) : 0;
    for(int i = 0; i < rnd_num*32; i++){
        uint16_t act0 = (data_type > 1) ? act_in[i] >> 8 : act_in[i];
        uint16_t act1 = (data_type > 1) ? act_in[i] & 0xFF : 0;
        uint16_t wt0 = (data_type > 1) ? wt_in[i] >> 8 : wt_in[i];
        uint16_t wt1 = (data_type > 1) ? wt_in[i] & 0xFF : 0;
        float fp_act0 = fp_to_float(data_type, act0);
        float fp_act1 = fp_to_float(data_type, act1);
        float fp_wt0 = fp_to_float(data_type, wt0);
        float fp_wt1 = fp_to_float(data_type, wt1);
        
        rm_rslt = rm_rslt + fp_act0 * fp_wt0 + fp_act1 * fp_wt1;
        //printf("rm_rslt = %f; fp_act0 = %f; fp_wt0 = %f; fp_act1 = %f; fp_wt1 = %f\n",rm_rslt, fp_act0, fp_wt0, fp_act1, fp_wt1);
    }
    printf("rm_rslt = %f\n", rm_rslt);
}

int tc_rtl_dot_element(int data_type, int deq_data_type, uint8_t act, int prep_wt, int prep_acc){
    // deq_data_type: 0:u8; 1:u4; 2:i8; 3:i4;
    // act * wt + acc, output 20 bit floating point data;
    int act_man;
    if(deq_data_type == 0 || deq_data_type == 1){
        act_man = act;
    }else if(deq_data_type == 2){
        act_man = (act << 24) >> 24;
    }else{
        act_man = (act << 28) >> 28;
    }

    int wt_s = prep_wt >> 19;
    int wt_e = (prep_wt & 0x7FFFF) >> 11; 
    int wt_m = prep_wt & 0x7FF;
    int wt_m_comp = wt_s == 0 ? wt_m : (0 - wt_m);

    int mul_exp = wt_e;
    int mul_man = act_man * wt_m_comp; // s-int-dec: [1]-[9]-[10];

    int acc_s = prep_acc >> 19;
    int acc_e = (prep_acc & 0x7FFFF) >> 11; 
    int acc_m = prep_acc & 0x7FF;
    int acc_m_comp = acc_s == 0 ? acc_m : (0 - acc_m);
    printf("mul_man = %x; mul_exp = %d; acc_man = %x; acc_man_align = %x; acc_exp = %d;\n", mul_man, mul_exp, acc_m, acc_m_comp, acc_e);

    int max_exp = mul_exp > acc_e ? mul_exp : acc_e;
    int mul_mv_bit = max_exp - mul_exp;
    int acc_mv_bit = max_exp - acc_e;
    int mul_man_mv = mul_mv_bit >= 31 ? 0 : mul_man >> mul_mv_bit;
    int acc_man_mv = acc_mv_bit >= 31 ? 0 : acc_m_comp >> acc_mv_bit;
    int mix_man = mul_man_mv + acc_man_mv; // s-i-d: [1]-[10]-[10];

    // find leading bit of mix result
    int mix_man_rslt_ori = mix_man < 0 ? (-mix_man - 1) : mix_man;
    int mix_sign = mix_man < 0 ? 1 : 0;
    int full_bw = 20; // s-i-d: [0]-[10]-[10];
    int flb_bit = flb(20, mix_man_rslt_ori); 
    int mix_man_rslt_mv = mix_man_rslt_ori << flb_bit;
    flb_bit = mix_man_rslt_ori == 0 ? 31 : flb_bit;
    int flb_exp_rslt = max_exp - flb_bit;

    printf("mix_man = %x; mix_man_ori = %x; flb_bit = %d; exp_rslt = %d;\n", mix_man, mix_man_rslt_ori, flb_bit, flb_exp_rslt);

    // output:
    int out_exp_pre = flb_exp_rslt + 9;
    int out_mv_bit  = out_exp_pre <= 0 ? 1 - out_exp_pre : 0;
    int out_exp     = out_exp_pre <= 0 ? 0               : out_exp_pre;
    int out_man     = out_mv_bit >= 32 ? 0 : mix_man_rslt_mv >> out_mv_bit; // 23bit
    printf("out_exp_pre = %d; out_exp = %d; out_man = %x;\n", out_exp_pre, out_exp, out_man);

    //final out
    int final_out_sign  = mix_sign;
    int final_out_exp   = out_exp >= 0xFF ? 0xFF : out_exp;
    int final_out_man   = out_man >> 12;
    int final_out       = (mix_sign << 19) | (final_out_exp << 11) | final_out_man;
    return final_out;
}

// uint16_t tc_dot_pack(int data_type_in, int data_type_out, int data_in) 
// {
//     // data_type_in: 0:fp16; 1:bf16.
//     // data_type_out: 0: f16; 1:f8; 2:u8; 4:u4; 8:s8; 16:s4;
//     int sign_in = data_in >> 19;
//     int exp_in  = (data_in & 0x7FFFF) >> 11;
//     int man_in  = data_in & 0x7FF;
//     int exp_in_bias = data_type_in == 0 ? FP16BIAS : BF16BIAS;
//     // fp16 silent nan = 0 1111-1 1000-0000-01= 0111-1110-0000-0001 = 16'h7E01;
//     if(data_type_out == 0){
//         if(data_type_in == 0){
//             int out_err = exp_in >= 0x1F;
//             if(out_err > 0){
//                 return 0x7E01;
//             }else{
//                 int f16_exp = exp_in & 0x1F;
//                 int f16_man = man_in & 0x3FF;
//                 //f16 s-e-m: [15][14:10][9:0]
//                 printf("f16exp = %d; f16man = %x;\n", f16_exp, f16_man);
//                 return (sign_in << 15) | (f16_exp << 10) | f16_man;
//             }
//         }else{
//             // bf16 silent nan = 0 1111-1111 100-0001 = 0111-1111-1100-0001 = 16'h7FC1;
//             int out_err = exp_in >= 0xFF;
//             if(out_err > 0){
//                 return 0x7FC1;
//             }else{
//                 int f16_exp = exp_in & 0xFF;
//                 int f16_man = man_in & 0x7F;
//                 //bf16 s-e-m: [15][14:7][6:0]
//                 printf("f16exp = %d; f16man = %x;\n", f16_exp, f16_man);
//                 return (sign_in << 15) | (f16_exp << 7) | f16_man;
//             }
//         }
//     }else if(data_type_out == 1){
//         // f8 e4m3; nan = 7F;
//         int f8_exp_pre  = exp_in - exp_in_bias + FP8BIAS;
//         int out_err     = f8_exp_pre >= 0xF;
//         int out_mv_bit  = f8_exp_pre <= 0 ? 1 - f8_exp_pre : 0;
//         int f8_exp      = f8_exp_pre <= 0 ? 0              : f8_exp_pre;
//         int f8_man      = out_mv_bit >= 32? 0 : man_in >> out_mv_bit; // 23bit
//         if(out_err > 0){
//             return 0x007F;
//         }else{
//             f8_man = (f8_man >> 7) & 0x7; // 1-10 >> 1-3
//             //f8 s-e-m: [7][6:3][2:0]
//             printf("f8exp = %d; f8man = %x;\n", f8_exp, f8_man);
//             return (sign_in << 15) | (f8_exp << 7) | f8_man;
//         }
//     }else{
//         int i_exp_pre = exp_in - exp_in_bias;
//         int mv_left_flag = i_exp_pre >= 0;
//         int ovf_flag = mv_left_flag == 1 && i_exp_pre > 7;
//         int mv_bit = i_exp_pre;
//         int man_mv = man_in << mv_bit;// man_in i-d: [1][10]
//         int u8_out_pre = man_mv >> 10;
//         int guard_bit = u8_out_pre & 1;
//         int round_bit = (man_mv >> 9) & 1;
//         int sticky_flag = (man_mv & 0x1FF) != 0;
//         printf("man_mv = %x; u8_pre = %x; guardbit = %x; round bit = %x; sticky_flag = %x;\n", man_mv, u8_out_pre, guard_bit, round_bit, sticky_flag);
//         int rne_bit = (sticky_flag | guard_bit) & round_bit;
//         int u8_out;
//         if(mv_left_flag == 0){
//             if(i_exp_pre == -1 && man_in != 0){
//                 u8_out = 1;
//             }else{
//                 u8_out = 0;
//             }
//         }else{
//             if(u8_out_pre == 0xFF | ovf_flag == 1){
//                 u8_out = 0xFF;
//             }else{
//                 u8_out = u8_out_pre + rne_bit;
//             }
//         }
//         int i8_out = sign_in == 1 ? (0 - u8_out) : u8_out;
//         printf("u8_out = %x(%d); i8_out = %x;\n", u8_out, u8_out, i8_out);
//         // data_type_out: 0: f16; 1:f8; 2:u8; 4:u4; 8:s8; 16:s4;
//         int u8_out_final;
//         if(data_type_out == 2){
//             u8_out_final = u8_out;
//         }else{
//             u8_out_final = 0;
//         }

//         int u4_out_final;
//         if(data_type_out == 4){
//             if(u8_out >= 0xF){
//                 u4_out_final = 0xF;
//             }else{
//                 u4_out_final = u8_out;
//             }
//         }else{
//             u4_out_final = 0;
//         }
//         int i8_out_pos_final;
//         if(data_type_out == 8 && sign_in == 0){
//             if(u8_out >= 0x7F){
//                 i8_out_pos_final = 0x7F;
//             }else{
//                 i8_out_pos_final = i8_out;
//             }
//         }else{
//             i8_out_pos_final = 0;
//         }
//         int i8_out_neg_final;
//         if(data_type_out == 8 && sign_in == 1){
//             if(u8_out >= 0x80){
//                 i8_out_neg_final = 0x80;
//             }else{
//                 i8_out_neg_final = i8_out;
//             }
//         }else{
//             i8_out_neg_final = 0;
//         }
//         int i4_out_pos_final;
//         if(data_type_out == 16 && sign_in == 0){
//             if(u8_out >= 0x7){
//                 i4_out_pos_final = 0x7;
//             }else{
//                 i4_out_pos_final = i8_out;
//             }
//         }else{
//             i4_out_pos_final = 0;
//         }
//         int i4_out_neg_final;
//         if(data_type_out == 16 && sign_in == 1){
//             if(u8_out >= 0x8){
//                 i4_out_neg_final = 0x8;
//             }else{
//                 i4_out_neg_final = i8_out;
//             }
//         }else{
//             i4_out_neg_final = 0;
//         }
//         printf("u8_out = %x; i8_pos = %x; i8_neg = %x; u4_out = %x; i4_pos = %x; i4_neg = %x;\n",u8_out_final, i8_out_pos_final, i8_out_neg_final, u4_out_final, i4_out_pos_final, i4_out_neg_final);
//         uint16_t output_int = u8_out_final | i8_out_pos_final | i8_out_neg_final | u4_out_final | i4_out_pos_final | i4_out_neg_final;
//         return output_int;
//     }
// }

// uint16_t tc_dot_pack(int data_type_in, int data_type_out, int data_in) 
// {
//     int comp_bit; // todo:
//     if(data_type == 0){
//         comp_bit = 0;
//     }else if(data_type == 1){
//         comp_bit = 0;
//     }else{
//         comp_bit = 0;
//     }

//     // init input data;
//     uint16_t act_in[32*rnd_num];
//     uint16_t wt_s_in[32*rnd_num];
//     uint16_t wt_z_in[32*rnd_num];
//     uint8_t wt_int_in[32*rnd_num];
//     uint16_t acc_in = 1;


//     int count;
//     count = read_data_from_file(data_name, act_in, 32*rnd_num, 0);
//     count = read_data_from_file(data_name, wt_int_in, 32*rnd_num, 32);
//     count = read_data_from_file(data_name, wt_s_in, 32*rnd_num, 20);
//     count = read_data_from_file(data_name, wt_z_in, 32*rnd_num, 10);
//     count = read_data_from_file(data_name, &acc_in, 1, 1);
//     // prep data
//     int prep_act[32];
//     int prep_wt_s[32];
//     int prep_wt_z[32];
//     int prep_wt[32];
//     int prep_err = 0;

//     // mul data
//     int mul_err;
//     int mul_sign0[32], mul_sign1[32];
//     int mul_exp0[32], mul_exp1[32];
//     int mul_man0[32], mul_man1[32];
    
//     // mid register data
//     int mid_err;
//     int mid_exp;
//     int mid_man;

//     printf("simulate start!\n");
//     for(int i = 0; i < rnd_num; i++){
//         for(int j = 0; j < 32; j++){
//             tc_rtl_unpack(act_in[32*i + j], data_type, (prep_act + j), &prep_err);
//             tc_rtl_unpack(wt_s_in[32*i + j], data_type, (prep_wt_s + j), &prep_err);
//             tc_rtl_unpack(wt_z_in[32*i + j], data_type, (prep_wt_z + j), &prep_err);
//             prep_wt[j] = tc_rtl_dot_element(data_type, deq_data_type, wt_int_in[32*i + j], prep_wt_int[j], prep_wt_s[j], prep_wt_z[j]);
//         }
//         // printf("prep_act:\n");
//         // for(int j = 0; j < 32; j++){
//         //     printf("%1x, %8x; %11x\n", prep_act[j] >>19, (prep_act[j] & 0x7FFFF)>>11, prep_act[j] & 0x7FF);
//         // }
//         // printf("prep_wt:\n");
//         // for(int j = 0; j < 32; j++){
//         //     printf("%1x, %8x; %11x\n", prep_wt[j] >>19, (prep_wt[j] & 0x7FFFF)>>11, prep_wt[j] & 0x7FF);
//         // }
//         // printf("round %d unpack complete!\n", i);
//         tc_rtl_multiply(data_type, prep_act, prep_wt, &mul_err, mul_sign0, mul_sign1, mul_exp0, mul_exp1, mul_man0, mul_man1);
//         // printf("round %d multiply complete!\n", i);
//         tc_rtl_accumulate(data_type, i, acc_in_flag, extra_bit, acc_in, &mid_err, &mid_exp, &mid_man, comp_bit, mul_err, mul_sign0, mul_sign1, mul_exp0, mul_exp1, mul_man0, mul_man1);
//         // printf("round %d accumulate complete!\n", i);
//         uint16_t rtl_f16_out = tc_rtl_output(data_type, mid_err, mid_exp, mid_man);

//         uint32_t rtl_f32_out = data_type == 0 ? fp16_2_fp32(rtl_f16_out) : (rtl_f16_out << 16);
//         float rtl_fp32_rslt = *(float *)&rtl_f32_out;
//         float rm_rslt = fp32_tensor_deq_rm(32*(i+1), data_type, deq_data_type, act_in, wt_int_in, wt_s_in, wt_z_in, acc_in_flag, acc_in, 0);
//         printf("rslt = %x; float rslt = %f; rm_rslt = %f\n", rtl_f16_out, rtl_fp32_rslt, rm_rslt);
//     }
// }

int main()
{
    // control flag
    int data_type = FLOAT16; //0: fp16; 1: bf16; 2: fp8 in & bf16 out
    int rnd_num = 344;
    int acc_in_flag = 1;
    int comp_bit; // todo:
    if(data_type == FLOAT16){
        comp_bit = 0x10;
    }else if(data_type == BFLOAT16){
        comp_bit = 0x10;
    }else{
        comp_bit = 0x410;
    }

    // init input data;
    uint16_t act_in[32*rnd_num];
    uint16_t wt_in[32*rnd_num];
    uint16_t acc_in = 1;
    data_setup(data_type, act_in, wt_in, &acc_in);
    // const char *act_data_name = "data_act.txt";  // activation 行 和wq相乘的
    // const char *wt_data_name = "data_wt.txt";   // weight 
    // const char *acc_data_name = "data_acc.txt";
    // int count;
    // count = read_data_from_file(act_data_name, act_in, 32*rnd_num, 0);
    // count = read_data_from_file(wt_data_name, wt_in, 32*rnd_num, 0);
    // count = read_data_from_file(acc_data_name, &acc_in, 1, 0);

    // prep data
    int prep_act[32];
    int prep_wt[32];
    int prep_err;

    // mul data
    int mul_err;
    int mul_sign0[32], mul_sign1[32];
    int mul_exp0[32], mul_exp1[32];
    int mul_man0[32], mul_man1[32];
    
    // mid register data
    int mid_err;
    int mid_exp;
    int mid_man;

    printf("simulate start!\n");
    for (int i = 0; i < rnd_num; i++) {
        for (int j = 0; j < 32; j++) {
            tc_rtl_unpack(act_in[32 * i + j], data_type, (prep_act + j), &prep_err);  // 解包激活数据
            tc_rtl_unpack(wt_in[32 * i + j], data_type, (prep_wt + j), &prep_err);    // 解包权重数据
        }
    
    // 乘法操作
    tc_rtl_multiply(data_type, prep_act, prep_wt, &mul_err, mul_sign0, mul_sign1, mul_exp0, mul_exp1, mul_man0, mul_man1);

    // 累加操作
    tc_rtl_accumulate(data_type, i, acc_in_flag, acc_in, &mid_err, &mid_exp, &mid_man, comp_bit, mul_err, mul_sign0, mul_sign1, mul_exp0, mul_exp1, mul_man0, mul_man1);
    }

    // 当所有块的乘加累加完成后，计算并输出最终结果
    uint16_t rtl_f16_out = tc_rtl_output(data_type, mid_err, mid_exp, mid_man);
    uint32_t rtl_f32_out = data_type == FLOAT16 ? fp16_2_fp32(rtl_f16_out) : (rtl_f16_out << 16);
    float rtl_fp32_rslt = *(float *)&rtl_f32_out;
    
    // float rm_rslt = fp32_rm(32 * rnd_num, data_type, act_in, wt_in, acc_in_flag, acc_in, 0);
    // printf("Final result: rslt = %x; float rslt = %f; rm_rslt = %f\n", rtl_f16_out, rtl_fp32_rslt, rm_rslt);
    
        
    return 0;
}