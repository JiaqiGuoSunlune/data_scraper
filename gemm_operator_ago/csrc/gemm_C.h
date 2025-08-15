#ifndef GEMM_C_H
#define GEMM_C_H

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>

// extern "C"{
//    #include "softfloat.h"
// }


// typedef unsigned int uint32_t;
// typedef unsigned short uint16_t;
// typedef unsigned char uint8_t;
// typedef unsigned short float16_t;
// typedef unsigned short bfloat16_t;
// typedef unsigned char float8_e4m3_t;


#define FLOAT16 0
#define BFLOAT16 1
#define FLOAT8E4M3 2

// fp32: 1_8_23
// fp16: 1_5_10
// bf16: 1_8_7
// f8_e4m3: 1_4_3
// bias = 2^(exp_bits-1)-1
#define FP32BIAS 127
#define FP16BIAS 15
#define BF16BIAS 127
#define FP8BIAS 7

uint32_t fp16_2_fp32(uint16_t f16); 

int read_data_from_file(const char *filename, uint16_t *array, int n, int start_pos);

void data_setup(int data_type, uint16_t *act_in, uint16_t *wt_in, uint16_t *acc_in); 

float fp32_tensor_rm(int data_num, int data_type, uint16_t *f16_d0, uint16_t *f16_d1, int acc_in_flag, uint16_t f16_acc, int print_en);

float fp32_tensor_deq_rm(int data_num, int data_type, int deq_type, uint16_t *f16_d0, uint8_t *f16_d1_int, uint16_t *f16_d1_s, uint16_t *f16_d1_z, int acc_in_flag, uint16_t f16_acc, int print_en);

float fp32_dot_element_rm(int data_type, uint16_t f16_d0, uint16_t f16_d1, uint16_t f16_d2, int print_en);

void unpack_f16(uint16_t fp_in, int data_type, int *err_out, int *exp_out, int *man_comp_out);

void tc_rtl_unpack(uint16_t fp_in, int data_type, int *prep_rslt, int *err_out);

void tc_rtl_multiply(int data_type, int *prep_data_act, int *prep_data_wt,
                    int *err_out, int *sign_out0, int *sign_out1, int *exp_out0, int *exp_out1, int *man_out0, int *man_out1);

int flb(int full_bw, int data);

void tc_rtl_accumulate(int data_type, int round_num, int acc_in_flag,
                        uint16_t acc_din, int *mid_err, int *mid_exp, int *mid_man, int comp_bit,
                        int err_in, int *sign_in0, int *sign_in1, int *exp_in0, int *exp_in1, int *man_in0, int *man_in1);

uint16_t tc_rtl_output(int data_type, int mid_err, int mid_exp, int mid_man);

float fp_to_float(int data_type, uint16_t din);

void rtl_tensor_top(int data_type, int rnd_num, int extra_bit, int acc_in_flag, const char *data_name);

int tc_rtl_dot_element(int data_type, int deq_data_type, uint8_t act, int prep_wt, int prep_acc);

// uint16_t tc_dot_pack(int data_type_in, int data_type_out, int data_in); 


#endif
