#ifndef GEMM_C_H
#define GEMM_C_H

#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <math.h>

// extern "C"{
//    #include "softfloat.h"
// }


//typedef unsigned int uint32_t;
//typedef unsigned short uint16_t;
//typedef unsigned char uint8_t;
//typedef unsigned short float16_t;
//typedef unsigned short bfloat16_t;
//typedef unsigned char float8_e4m3_t;


#define FLOAT16 0
#define BFLOAT16 1
#define FLOAT8E4M3 2

#define F32BIAS 127
#define F16BIAS 15
#define BF16BIAS 127
#define F8E4M3BIAS 7

void data_setup(int data_type, uint16_t *act_in, uint16_t *wt_in, uint16_t *err_info);

uint32_t fp16_2_fp32(uint16_t f16);

void unpack_f16(uint16_t f16_in, int *mantissa, int *exp_out);

void unpack_bf16(uint16_t f16_in, int *mantissa, int *exp_out);

void unpack_f8(uint8_t f16_in, int *mantissa, int *exp_out);

float fp32_rm(int data_num, uint16_t *f16_d0, uint16_t *f16_d1, uint16_t fl6_accu);

void fused_multiply(int data_type, uint16_t f16_d0, uint16_t f16_d1, int *mantissa_out, int *exp_out, uint16_t *err_info);

uint16_t fused_accumulate(int data_type, int data_num, int csa_bw, int *mantissa_in, int *exp_in, uint16_t *err_info, uint16_t accu_data);

#endif
